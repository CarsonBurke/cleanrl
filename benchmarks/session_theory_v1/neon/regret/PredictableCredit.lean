import WriteCharge

/-!
# When a forecast made before the act measures the price of a write

A delayed reading X need not be Gaussian. A is its conditional mean before
fresh act luck. A proposed p may use any function of that pre-act history.
We score in half-square units so that a difference of two exact forecasts
has precisely the same units as the quadratic cost in WriteCharge.

The histories on the two sides of a write may be different summaries.
The exact difference of their observed scores is the cost of that write
plus a difference of two fitting errors. Individual scores lower-bound
predictable signal in expectation. Their difference need not lower-bound
the benefit of keeping the finer history.
-/

namespace PredictableCredit
open Finset WriteCharge
open scoped RealInnerProductSpace
noncomputable section

variable {Ω K L E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]

variable (μ : Ω → ℝ)

/-- Only X is observed after the act. The predictor is fixed before it. -/
def grade (X p : Ω → E) :=
  ∑ i, μ i * (⟪X i,p i⟫ - ‖p i‖^2/2)

theorem expand (X p : Ω → E) :
    grade μ X p = risk μ X 0 - risk μ X p := by
  unfold grade risk
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [Pi.zero_apply, sub_zero, norm_sub_sq_real]
  ring

variable {h : Ω → K} {X : Ω → E} {a : K → E}

/-- Predictability, expressed by factoring p through the recorded past,
eliminates the cross term with later luck. -/
theorem signal (ha : fitted μ h X a) (p : K → E) :
    grade μ X (p ∘ h) = risk μ (a ∘ h) 0 - risk μ (a ∘ h) (p ∘ h) := by
  rw [← expand]
  have hz := ha p
  unfold grade
  apply sub_eq_zero.mp
  rw [← sum_sub_distrib]
  refine Eq.trans ?_ hz
  refine sum_congr rfl fun i _ => ?_
  simp only [Function.comp_apply, inner_sub_left]
  ring

theorem lower_bound (ha : fitted μ h X a) (hμ : ∀ i, 0 ≤ μ i) (p : K → E) :
    grade μ X (p ∘ h) ≤ risk μ (a ∘ h) 0 := by
  rw [signal μ ha]
  exact sub_le_self _ (sum_nonneg fun i _ => div_nonneg
    (mul_nonneg (hμ i) (sq_nonneg _)) (by norm_num))

theorem read_error {κ : Ω → L} (ha : fitted μ h X a)
    (hc : ∀ x y, h x = h y → κ x = κ y) (p : L → E) :
    grade μ X (p ∘ κ) = risk μ (a ∘ h) 0 - risk μ (a ∘ h) (p ∘ κ) := by
  rw [expand, quadratic μ ha hc p]
  have hzero := quadratic μ ha hc (fun _ : L => (0:E))
  rw [show (fun _ : L => (0:E)) ∘ κ = (0 : Ω → E) by rfl] at hzero
  rw [hzero]
  ring

/-- At a compressed forecast, one term is a price of discarded information
and a second is a price of using the information that remains poorly. -/
theorem two_shortfalls {κ : Ω → L} {p : L → E} (ha : fitted μ h X a)
    (hc : ∀ x y, h x = h y → κ x = κ y) (hp : fitted μ κ (a ∘ h) p)
    (q : L → E) :
    grade μ X (q ∘ κ) =
      risk μ (a ∘ h) 0 - risk μ (a ∘ h) (p ∘ κ) - risk μ (p ∘ κ) (q ∘ κ) := by
  rw [read_error μ ha hc, quadratic μ hp (fun _ _ e => e) q]
  ring

/-- Grading two records learned with different accuracy can misprice a
write in either direction. The two errors enter with opposite signs. -/
theorem priced_write {B : Type*} {κ : Ω → L} {τ : Ω → B}
    {p : L → E} {q : B → E}
    (ha : fitted μ h X a) (hf : ∀ x y, h x = h y → κ x = κ y)
    (hc : ∀ x y, κ x = κ y → τ x = τ y)
    (hp : fitted μ κ (a ∘ h) p) (hq : fitted μ τ (a ∘ h) q)
    (p' : L → E) (q' : B → E) :
    grade μ X (p' ∘ κ) - grade μ X (q' ∘ τ) =
      risk μ (p ∘ κ) (q ∘ τ) - risk μ (p ∘ κ) (p' ∘ κ) +
        risk μ (q ∘ τ) (q' ∘ τ) := by
  have hτ : ∀ x y, h x = h y → τ x = τ y := fun x y e => hc x y (hf x y e)
  rw [two_shortfalls μ ha hf hp, two_shortfalls μ ha hτ hq, quadratic μ hp hc q]
  ring

end
end PredictableCredit

#print axioms PredictableCredit.signal
#print axioms PredictableCredit.lower_bound
#print axioms PredictableCredit.read_error
#print axioms PredictableCredit.two_shortfalls
#print axioms PredictableCredit.priced_write
