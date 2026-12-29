import Mathlib.Tactic

/-!
# Learning a contrast using only observed pay

Condition on the whole history available before the command. The command
has law p. Y is one fixed, integrable label under the actual subsequent
learner. It may be the rest of the pay or a prefix label from LivedLines.
The map f must be fixed before seeing this outcome. Centering is under p,
including all private randomization used to issue the command.

The score is a way to fit a forecast of pay. It adds nothing to the pay.
Its control interpretation requires coverage of the supplied change by p
and the same law of the future conditional on the first command. Only the
first likelihood ratio enters. A competing change that puts mass outside the
support of p is outside the bound. These are population identities, with no assertion
that a long expected contrast is estimated precisely from one observation.
-/

namespace ContrastScore
noncomputable section
open Finset

variable {A O : Type*} [Fintype A] [Fintype O]

def mean (p f : A → ℝ) : ℝ := ∑ a, p a * f a

def center (p f : A → ℝ) (a : A) := f a - mean p f

def score (p f μ : A → ℝ) : ℝ :=
  ∑ a, p a * (2 * center p f a * μ a - center p f a ^ 2)

def excess (p f μ : A → ℝ) : ℝ :=
  ∑ a, p a * (center p f a - center p μ a) ^ 2

theorem centered (p f : A → ℝ) (hp : ∑ a, p a = 1) :
    ∑ a, p a * center p f a = 0 := by
  simp only [center, mul_sub, sum_sub_distrib, ← sum_mul, hp, one_mul, mean, sub_self]

/-- A finite conditional law of a possibly noisy payoff Y. -/
theorem lived_score (p f : A → ℝ) (w Y : A → O → ℝ)
    (hw : ∀ a, ∑ o, w a o = 1) :
    (∑ a, p a * ∑ o, w a o *
      (2 * center p f a * Y a o - center p f a ^ 2)) =
      score p f (fun a => mean (w a) (Y a)) := by
  unfold score
  refine sum_congr rfl fun a _ => ?_
  congr 1
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hw, one_mul, mean, mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => by ring

/-- The common level of the conditional mean cancels. -/
theorem score_identity (p f μ : A → ℝ) (hp : ∑ a, p a = 1) :
    score p f μ = (∑ a, p a * center p μ a ^ 2) - excess p f μ := by
  calc
    _ = ∑ a, (p a * center p μ a ^ 2 -
        p a * (center p f a - center p μ a) ^ 2 +
        p a * center p f a * (2 * mean p μ)) := by
      unfold score
      exact sum_congr rfl fun a _ => by unfold center; ring
    _ = _ := by rw [sum_add_distrib, ← sum_mul, centered p f hp, zero_mul,
                      add_zero, sum_sub_distrib, excess]

theorem forecast_loss (p f μ : A → ℝ) (hp : ∑ a, p a = 1) :
    score p μ μ - score p f μ = excess p f μ := by
  rw [score_identity p μ μ hp, score_identity p f μ hp]
  simp [excess]

/-- q = p w is the explicit support premise. At command a with p a = 0
    this requires q a = 0 too. Near zero the factor in the bound can be large. -/
theorem supplied_change (p q w f μ : A → ℝ)
    (hp : ∑ a, p a = 1) (hq : ∑ a, q a = 1)
    (hp0 : ∀ a, 0 ≤ p a) (cover : ∀ a, q a = p a * w a) :
    ((mean q f - mean p f) - (mean q μ - mean p μ)) ^ 2 ≤
      (∑ a, p a * (w a - 1) ^ 2) * (score p μ μ - score p f μ) := by
  have hz : ∑ a, (q a - p a) = 0 := by rw [sum_sub_distrib, hq, hp, sub_self]
  have he : (mean q f - mean p f) - (mean q μ - mean p μ) =
      ∑ a, p a * (w a - 1) * (center p f a - center p μ a) := by
    symm
    calc
      _ = ∑ a, ((q a * f a - p a * f a) - (q a * μ a - p a * μ a) -
          (q a - p a) * (mean p f - mean p μ)) :=
        sum_congr rfl fun a _ => by rw [cover]; unfold center; ring
      _ = _ := by rw [sum_sub_distrib, ← sum_mul, hz, zero_mul, sub_zero]
                  simp only [sum_sub_distrib, mean]
  rw [he, forecast_loss p f μ hp, excess]
  apply Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul
  · exact fun i _ => mul_nonneg (hp0 i) (sq_nonneg _)
  · exact fun i _ => mul_nonneg (hp0 i) (sq_nonneg _)
  · exact fun i _ => le_of_eq (by ring)

/-- If p never issues true and q always does, a false lead of any size
    costs exactly zero score. -/
theorem no_support (x : ℝ) :
    let p : Bool → ℝ := fun a => if a then 0 else 1
    let q : Bool → ℝ := fun a => if a then 1 else 0
    let μ : Bool → ℝ := fun a => if a then x else 0
    score p μ μ - score p 0 μ = 0 ∧ mean q μ - mean p μ = x := by
  simp [score, center, mean]

/-! ## Extrapolating one line in the actual clock

Fix a contrast whose true and fitted rate and cost are shared over the
specified clocks. This requires a common prefix law and terminal program,
or a premise giving the same two conditional means. The averaging law may be
the actual clock distribution conditional on a read. Replicating a label at
several clocks does not give independent terminal measurements.
-/

def spread (p L : A → ℝ) := ∑ a, p a * (L a - mean p L) ^ 2

theorem clock_loss (p L : A → ℝ) (hp : ∑ a, p a = 1) (r c : ℝ) :
    (∑ a, p a * (L a * r - c) ^ 2) =
      spread p L * r ^ 2 + (mean p L * r - c) ^ 2 := by
  calc
    _ = ∑ a, (p a * (L a - mean p L) ^ 2 * r ^ 2 +
          p a * (mean p L * r - c) ^ 2 +
          p a * center p L a * (2 * r * (mean p L * r - c))) :=
      sum_congr rfl fun a _ => by unfold center; ring
    _ = _ := by
      rw [sum_add_distrib, ← sum_mul, centered p L hp, zero_mul, add_zero,
          sum_add_distrib, ← sum_mul, ← sum_mul, hp, one_mul, spread]

/-- Exact slack in the one-contrast extrapolation inequality. -/
theorem clock_slack (V m x r c : ℝ) :
    (V + (x - m)^2) * (V * r^2 + (m*r - c)^2) - V * (x*r - c)^2 =
      (V*r - (x-m)*(m*r-c))^2 := by ring

theorem clock_bound (p L : A → ℝ) (hp : ∑ a, p a = 1)
    (hv : 0 < spread p L) (x r c : ℝ) :
    (x*r - c) ^ 2 ≤ (1 + (x - mean p L)^2 / spread p L) *
      ∑ a, p a * (L a * r - c)^2 := by
  rw [clock_loss p L hp]
  have h := sub_nonneg.mp ((clock_slack (spread p L) (mean p L) x r c).symm ▸
    sq_nonneg (spread p L * r - (x-mean p L)*(mean p L*r-c)))
  rw [show 1 + (x - mean p L)^2 / spread p L =
      (spread p L + (x-mean p L)^2) / spread p L by field_simp,
      div_mul_eq_mul_div, le_div_iff₀ hv, mul_comm _ (spread p L)]
  exact h

theorem clock_sharp (V m x : ℝ) :
    let r := x - m
    let c := m*r - V
    (V + (x-m)^2) * (V*r^2 + (m*r-c)^2) = V * (x*r-c)^2 := by
  dsimp
  ring

theorem single_clock (m x u : ℝ) :
    m*u - m*u = 0 ∧ x*u - m*u = (x-m)*u := by constructor <;> ring

#print axioms lived_score
#print axioms score_identity
#print axioms supplied_change
#print axioms no_support
#print axioms clock_loss
#print axioms clock_bound
#print axioms clock_sharp

end
end ContrastScore
