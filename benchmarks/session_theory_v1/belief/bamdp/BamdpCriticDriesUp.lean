import BamdpNoisySlope
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# A critic can dry up too, unless it takes acts in units of the agent's own spread

An agent that reads the slope of its spread from a worth of acts it has LEARNED from its own acts is only as good at the edge as that worth. A departure `A` truly brings `b A²` and costs `a A²`, looking pays (`a < b`), and the cost is known. The gain is held as `β A²` and learned from the agent's own departures, by the slope of its squared error, `ρ` fast; the log of what is shown, `u`, follows the held worth, `r` fast.

* `same`: `u - (r / (2 ρ)) far β` never changes, `far a b β = (a - β) - (b - a) log ((b - β) / (b - a))`.
* `above`: so with `u` to begin with more than `(r / (2 ρ)) far β₀`, it is never less than what it has over that.
* `below`: with less, and `β₀ < a`, the held gain never reaches the cost, and `u` dies at least as fast as one over the time, though looking truly pays. The line between is exact, and lower the more it pays.
* `in_units`: let the critic hold the gain `θ` of a departure in units of the spread it was made with. Then from ANY start `u` stays above `e^m`, for good, for any `m ≤ log u₀` with `m + (r / (2 ρ)) (a e^m - θ₀) ≤ log u₀`: so above `u₀ e^{-r a u₀ / (2 ρ)}` from `θ₀ = 0`.

**Why.** The pull goes as `u`, but in plain acts what tells the critic of a bend goes as `u²`: what is left to learn from is finite if `u` dies. In units of the spread the news comes at the same pace whatever the spread, and `log u + (r / (2 ρ)) θ` only ever rises, at `r u (b - a)`.

**Reading.** The same thing thrice: spread moved in ratio (`BamdpInRatio`), noise that shrinks with it (`BamdpNoisySlope`), and now what the critic sees. What an agent learns with must not go blind to its departures as they get small. It says to show a critic the draw behind the act, or the act beside the agent's mean over its spread, as well as the act.

## Limits

* Units mend the pace of learning, not how much there is to be learned: with noise `σ` in the return it takes of the order of `σ² / (u (b - a))²` draws to tell that looking pays, in any units. That noise isn't in this flow.
* The gain `b` stands still here. In truth it is what use makes of news, and moves with it. For units of the spread `BamdpAllThree` has that.
* A held gain in units of the spread is only true for the spread it was learned at, so it lags as the spread moves. That is in the flow (`θ` runs after `u b`).
* One way, a worth with just a bend, no slope in the act, exact means.
-/

namespace Bamdp
namespace CriticDriesUp

open Set

/-- How much spread it takes, but for `r / (2 ρ)`, to learn the gain up from `β` before the cost has won. -/
noncomputable def far (a b β : ℝ) : ℝ := (a - β) - (b - a) * Real.log ((b - β) / (b - a))

theorem far_nonneg {a b β : ℝ} (ab : a < b) (h : β < b) : 0 ≤ far a b β := by
  have p : 0 < b - a := by linarith
  have := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos (by linarith : 0 < b - β) p)) p.le
  rw [mul_sub, mul_div_cancel₀ _ p.ne'] at this
  unfold far; linarith

theorem far_le {a b β : ℝ} (ab : a < b) (h : β ≤ a) : far a b β ≤ a - β := by
  have p : 0 < b - a := by linarith
  have := mul_nonneg p.le (Real.log_nonneg ((one_le_div p).2 (by linarith : b - a ≤ b - β)))
  unfold far; linarith

variable {a b r ρ : ℝ} {l β : ℝ → ℝ}

/-- What is held never quite gets to `b`. -/
theorem under (ρ0 : 0 ≤ ρ) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * Real.exp (l t) * (β t - a)) t)
    (dβ : ∀ t, 0 ≤ t → HasDerivAt β (2 * ρ * Real.exp (l t) ^ 2 * (b - β t)) t) (h0 : β 0 < b) {t : ℝ} (t0 : 0 ≤ t) : β t < b := by
  have le : ∀ s, 0 ≤ s → β s ≤ b := fun s hs => by
    have := OffTheEdge.stays (f := fun x => -β x) (m := -b) (fun x hx => (dβ x hx).neg) (by simpa using h0.le) (fun x _ h => by
      have : 0 ≤ 2 * ρ * Real.exp (l x) ^ 2 * (β x - b) := mul_nonneg (by positivity) (by linarith)
      linarith) hs
    linarith
  have cl : ContinuousOn (fun s => Real.exp (l s) ^ 2) (Icc 0 t) := fun s hs => ((dl s hs.1).continuousAt.rexp.pow 2).continuousWithinAt
  obtain ⟨M, hM⟩ := isCompact_Icc.bddAbove_image cl
  have d : ∀ x ∈ Icc 0 t, HasDerivAt (fun s => (b - β s) * Real.exp (2 * ρ * M * s)) (2 * ρ * (b - β x) * (M - Real.exp (l x) ^ 2) * Real.exp (2 * ρ * M * x)) x := fun x hx => by
    convert ((dβ x hx.1).const_sub b).mul (((hasDerivAt_id x).const_mul (2 * ρ * M)).exp) using 1
    · funext x; simp
    · simp only [id_eq]; ring
  have mono : MonotoneOn (fun s => (b - β s) * Real.exp (2 * ρ * M * s)) (Icc 0 t) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 t) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).hasDerivWithinAt) (fun x hx => ?_)
    have hx := interior_subset hx
    have m := hM (mem_image_of_mem _ hx)
    have := le x hx.1
    exact mul_nonneg (mul_nonneg (mul_nonneg (by positivity) (by linarith)) (by simpa using m)) (Real.exp_pos _).le
  have := mono (left_mem_Icc.2 t0) (right_mem_Icc.2 t0) t0
  simp only [mul_zero, Real.exp_zero, mul_one] at this
  have : 0 < (b - β t) * Real.exp (2 * ρ * M * t) := lt_of_lt_of_le (by linarith) this
  linarith [pos_of_mul_pos_left this (Real.exp_pos _).le]

/-- **What doesn't change.** -/
theorem same (ab : a < b) (ρ0 : 0 < ρ) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * Real.exp (l t) * (β t - a)) t)
    (dβ : ∀ t, 0 ≤ t → HasDerivAt β (2 * ρ * Real.exp (l t) ^ 2 * (b - β t)) t) (h0 : β 0 < b) {t : ℝ} (t0 : 0 ≤ t) :
    Real.exp (l t) - r / (2 * ρ) * far a b (β t) = Real.exp (l 0) - r / (2 * ρ) * far a b (β 0) := by
  have p : b - a ≠ 0 := by linarith
  have d : ∀ x, 0 ≤ x → HasDerivAt (fun s => Real.exp (l s) - r / (2 * ρ) * far a b (β s)) 0 x := fun x hx => by
    have q : b - β x ≠ 0 := by linarith [under ρ0.le dl dβ h0 hx]
    have h := (dl x hx).exp.sub ((((dβ x hx).const_sub a).sub (((((dβ x hx).const_sub b).div_const (b - a)).log (div_ne_zero q p)).const_mul (b - a))).const_mul (r / (2 * ρ)))
    unfold far
    convert h using 1
    field_simp; ring
  have h1 := OffTheEdge.stays d le_rfl (fun _ _ _ => le_rfl) t0
  have h2 := OffTheEdge.stays (fun x hx => (d x hx).neg) le_rfl (fun _ _ _ => by simp) t0
  simp only [Pi.neg_apply] at h2
  linarith

/-- **Enough spread to begin with: kept for good.** -/
theorem above (ab : a < b) (r0 : 0 ≤ r) (ρ0 : 0 < ρ) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * Real.exp (l t) * (β t - a)) t)
    (dβ : ∀ t, 0 ≤ t → HasDerivAt β (2 * ρ * Real.exp (l t) ^ 2 * (b - β t)) t) (h0 : β 0 < b) {t : ℝ} (t0 : 0 ≤ t) :
    Real.exp (l 0) - r / (2 * ρ) * far a b (β 0) ≤ Real.exp (l t) := by
  rw [← same ab ρ0 dl dβ h0 t0]
  have := mul_nonneg (show 0 ≤ r / (2 * ρ) by positivity) (far_nonneg ab (under ρ0.le dl dβ h0 t0))
  linarith

/-- **Too little: the critic dries up**, and looking dies, whatever it would bring. -/
theorem below (ab : a < b) (r0 : 0 < r) (ρ0 : 0 < ρ) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * Real.exp (l t) * (β t - a)) t)
    (dβ : ∀ t, 0 ≤ t → HasDerivAt β (2 * ρ * Real.exp (l t) ^ 2 * (b - β t)) t) (h0 : β 0 < a) {κ : ℝ} (κ0 : 0 < κ) (hκ : κ + 2 * ρ / r * Real.exp (l 0) ≤ far a b (β 0)) {t : ℝ} (t0 : 0 ≤ t) :
    β t ≤ a - κ ∧ Real.exp (l t) ≤ 1 / (Real.exp (-l 0) + r * κ * t) := by
  have hf : ∀ s, 0 ≤ s → κ ≤ far a b (β s) := fun s hs => by
    have e := same ab ρ0 dl dβ (h0.trans ab) hs
    have e' : 2 * ρ / r * (Real.exp (l s) - r / (2 * ρ) * far a b (β s)) = 2 * ρ / r * Real.exp (l s) - far a b (β s) := by field_simp
    have e'' : 2 * ρ / r * (Real.exp (l 0) - r / (2 * ρ) * far a b (β 0)) = 2 * ρ / r * Real.exp (l 0) - far a b (β 0) := by field_simp
    rw [e, e''] at e'
    have : 0 < 2 * ρ / r * Real.exp (l s) := by positivity
    linarith
  have hβ : ∀ s, 0 ≤ s → β s ≤ a - κ := fun s hs => by
    have lt : β s < a := by
      by_contra! h
      obtain ⟨x, hx, ex⟩ := intermediate_value_Icc hs (fun y hy => (dβ y hy.1).continuousAt.continuousWithinAt) ⟨h0.le, h⟩
      have := hf x hx.1
      rw [ex, far, div_self (by linarith : b - a ≠ 0), Real.log_one] at this
      linarith
    linarith [hf s hs, far_le ab lt.le]
  refine ⟨hβ t t0, ?_⟩
  have h := OffTheEdge.stays (f := fun x => Real.exp (-l x) - r * κ * x) (m := Real.exp (-l 0)) (fun x hx => (dl x hx).neg.exp.sub ((hasDerivAt_id x).const_mul (r * κ))) (by simp) (fun x hx _ => by
    have e : Real.exp (-l x) * Real.exp (l x) = 1 := by rw [← Real.exp_add]; simp
    have : Real.exp (-l x) * -(r * Real.exp (l x) * (β x - a)) = r * (a - β x) := by linear_combination (-(r * (β x - a))) * e
    simp only [Pi.neg_apply]
    rw [this]
    have := mul_le_mul_of_nonneg_left (hβ x hx) r0.le
    linarith) t0
  have q : 0 < Real.exp (-l 0) + r * κ * t := by positivity
  rw [le_div_iff₀ q]
  calc Real.exp (l t) * (Real.exp (-l 0) + r * κ * t) ≤ Real.exp (l t) * Real.exp (-l t) := mul_le_mul_of_nonneg_left (by linarith) (Real.exp_pos _).le
    _ = 1 := by rw [← Real.exp_add]; simp

/-- **In units of its own spread the critic keeps up**, from any start. `θ` is the gain held for a departure of the size of the spread. -/
theorem in_units (ab : a ≤ b) (a0 : 0 ≤ a) (r0 : 0 ≤ r) (ρ0 : 0 < ρ) {θ : ℝ → ℝ} (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * (θ t - Real.exp (l t) * a)) t)
    (dθ : ∀ t, 0 ≤ t → HasDerivAt θ (2 * ρ * (Real.exp (l t) * b - θ t)) t) {m : ℝ} (hm : m ≤ l 0) (small : m + r / (2 * ρ) * (a * Real.exp m - θ 0) ≤ l 0) {t : ℝ} (t0 : 0 ≤ t) :
    Real.exp m ≤ Real.exp (l t) := by
  have k0 : 0 ≤ r / (2 * ρ) := by positivity
  have P : ∀ s, 0 ≤ s → l 0 + r / (2 * ρ) * θ 0 ≤ l s + r / (2 * ρ) * θ s := fun s hs =>
    OffTheEdge.stays (f := fun x => l x + r / (2 * ρ) * θ x) (fun x hx => (dl x hx).add ((dθ x hx).const_mul _)) le_rfl (fun x _ _ => by
      have : r * (θ x - Real.exp (l x) * a) + r / (2 * ρ) * (2 * ρ * (Real.exp (l x) * b - θ x)) = r * Real.exp (l x) * (b - a) := by field_simp; ring
      rw [this]
      exact mul_nonneg (by positivity) (by linarith)) hs
  refine Real.exp_le_exp.2 (OffTheEdge.stays dl hm (fun x hx h => mul_nonneg r0 ?_) t0)
  have e := mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 h.le) a0
  by_contra! bad
  have := mul_le_mul_of_nonneg_left (show θ x ≤ a * Real.exp m by linarith) k0
  linarith [P x hx]

end CriticDriesUp
end Bamdp
#print axioms Bamdp.CriticDriesUp.under
#print axioms Bamdp.CriticDriesUp.same
#print axioms Bamdp.CriticDriesUp.above
#print axioms Bamdp.CriticDriesUp.below
#print axioms Bamdp.CriticDriesUp.in_units
