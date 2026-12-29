import Mathlib.Tactic

/-!
# No finite-record dominance of the raw score

One deterministic pay function, no later actions. The four commands
are equiprobable. Their scores are -2, -1, 1, 2 as in a local tilt
with probabilities (1+t z)/4 around zero. The effect being estimated
is the slope of mean pay at zero.

Two distinct commands give full rank for affine pay. Every reader
exact for that class on such records can be worse than the raw score
when the true pay is a smooth cubic. The counterexample includes an
intercept and a zero true state baseline.
-/

namespace LuckBarrier
noncomputable section

inductive Command
  | left | innerLeft | innerRight | right
  deriving DecidableEq, Fintype

open Command
def score : Command → ℝ
  | left => -2
  | innerLeft => -1
  | innerRight => 1
  | right => 2

def mean (f : Command → ℝ) :=
  (f left + f innerLeft + f innerRight + f right) / 4

def effect (f : Command → ℝ) := mean (fun a => score a * f a)
def affine (α β : ℝ) (a : Command) := α + β * score a
def cubic (a : Command) := (5 * score a - score a ^ 3) / 4

theorem affine_effect (α β : ℝ) : effect (affine α β) = 5 * β / 2 := by
  simp [effect, mean, affine, score]
  ring

theorem clean : mean cubic = 0 ∧ effect cubic = 1 ∧ ∀ a, score a * cubic a = 1 := by
  norm_num [mean, effect, cubic, score]
  intro a
  cases a <;> norm_num [score]

abbrev Reader := Command → ℝ → Command → ℝ → ℝ

def Exact (R : Reader) := ∀ a b : Command, a ≠ b → ∀ α β,
  R a (affine α β a) b (affine α β b) = effect (affine α β)

def raw : Reader := fun a y b z => (score a * y + score b * z) / 2

def risk (f : Command → ℝ) (R : Reader) :=
  mean fun a => mean fun b => (R a (f a) b (f b) - effect f) ^ 2

theorem raw_zero : risk cubic raw = 0 := by norm_num [risk, raw, mean, effect, cubic, score]

/-- The exactness demand is satisfiable. A and B name the two
distinct commands, so the denominator is nonzero on the claimed rows. -/
def interpolate : Reader :=
  fun a y b w => 5 * ((w-y)/(score b - score a)) / 2

theorem possible : Exact interpolate := by
  intro a b h α β
  have hn : score b - score a ≠ 0 := by
    cases a <;> cases b <;> norm_num [score] at *
  rw [affine_effect, interpolate, affine, affine]
  field_simp
  ring

/-- Both same-sign pairs of distinct magnitudes look perfectly
affine. They occur in both orders with total probability 1/4. -/
theorem wrong_sign {R : Reader} (h : Exact R) :
    R left (cubic left) innerLeft (cubic innerLeft) = -5/4 ∧
    R innerLeft (cubic innerLeft) left (cubic left) = -5/4 ∧
    R innerRight (cubic innerRight) right (cubic right) = -5/4 ∧
    R right (cubic right) innerRight (cubic innerRight) = -5/4 := by
  have h₁ := h left innerLeft (by decide) (-3/2) (-1/2)
  have h₂ := h innerLeft left (by decide) (-3/2) (-1/2)
  have h₃ := h innerRight right (by decide) (3/2) (-1/2)
  have h₄ := h right innerRight (by decide) (3/2) (-1/2)
  norm_num [affine_effect, affine, cubic, score, effect, mean] at h₁ h₂ h₃ h₄ ⊢
  exact ⟨h₁,h₂,h₃,h₄⟩

theorem lower {R : Reader} (h : Exact R) : 81/64 ≤ risk cubic R := by
  obtain ⟨h₁,h₂,h₃,h₄⟩ := wrong_sign h
  let d (a b : Command) := (R a (cubic a) b (cubic b) - effect cubic) ^ 2
  have hn (a b : Command) : 0 ≤ d a b := sq_nonneg _
  have he : d left innerLeft + d innerLeft left + d innerRight right + d right innerRight =
      81 / 4 := by
    unfold d
    rw [h₁,h₂,h₃,h₄,clean.2.1]
    norm_num
  change 81 / 64 ≤ mean (fun a => mean (d a))
  simp only [mean]
  linarith only [he, hn left left, hn left innerRight, hn left right,
    hn innerLeft innerLeft, hn innerLeft innerRight, hn innerLeft right,
    hn innerRight left, hn innerRight innerLeft, hn innerRight innerRight,
    hn right left, hn right innerLeft, hn right right]

/-! ## Tying the control and forecast weights

For one fair sign z, pay z, feature z+κ, the raw score times pay
is one. The act prediction with weight t is t. Using b to control
the mark gives 1-κ z b. Sharing a weight between these two uses
can change the population optimum itself.
-/

def joint (κ t b : ℝ) := ((1 - κ*b - t)^2 + (1 + κ*b - t)^2) / 2

theorem separate (κ t b : ℝ) : joint κ t b = (1-t)^2 + (κ*b)^2 := by
  unfold joint; ring

theorem tied (κ t : ℝ) :
    joint κ t t = joint κ 1 0 + κ^2/(1+κ^2) +
      (1+κ^2) * (t - 1/(1+κ^2))^2 := by
  rw [separate, separate]
  have h : 0 < 1 + κ^2 := by positivity
  field_simp
  ring

theorem unique_min (κ t : ℝ) :
    joint κ t t ≤ joint κ (1/(1+κ^2)) (1/(1+κ^2)) ↔ t = 1/(1+κ^2) := by
  rw [tied, tied κ (1/(1+κ^2)), sub_self, zero_pow (by decide : 2 ≠ 0), mul_zero, add_zero,
    add_le_iff_nonpos_right]
  have hp : 0 < 1 + κ^2 := by positivity
  constructor
  · intro h
    rcases (sq_nonneg (t - 1/(1+κ^2))).eq_or_lt with hz | hz
    · exact sub_eq_zero.mp (sq_eq_zero_iff.mp hz.symm)
    · exact ((mul_pos hp hz).not_ge h).elim
  · rintro rfl; simp

end
end LuckBarrier

#print axioms LuckBarrier.clean
#print axioms LuckBarrier.possible
#print axioms LuckBarrier.raw_zero
#print axioms LuckBarrier.wrong_sign
#print axioms LuckBarrier.lower
#print axioms LuckBarrier.tied
#print axioms LuckBarrier.unique_min
