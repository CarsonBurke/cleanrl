import Mathlib.Tactic

/-!
# A singular or expanding update on a deterministic two-turn return

Every turn pays one. All claims share one scalar weight and the exact
terminal value. A pass reads the two remaining clocks in order, 2 then 1.
The implicit update uses the new weight only in the successor claim.
-/

namespace ImplicitTeaching
noncomputable section

def value : ℕ → ℝ
  | 0 => 0
  | h + 1 => 1 + value h

def claim (w h : ℝ) : ℝ := h * w

theorem terminal (w : ℝ) : claim w 0 = 0 := zero_mul w

theorem realizable (h : ℕ) : claim 1 h = value h := by
  induction h with
  | zero => exact terminal 1
  | succ h ih => rw [value, ← ih]; simp [claim, add_comm]

/-- The current claim uses the old weight, the successor the new one. -/
def Teaches (α h w w' : ℝ) : Prop :=
  w' = w + α * h * (1 + claim w' (h - 1) - claim w h)

theorem teaches_iff (α h w w' : ℝ) :
    Teaches α h w w' ↔
      (1 - α * h * (h - 1)) * (w' - 1) = (1 - α * h ^ 2) * (w - 1) := by
  unfold Teaches claim
  constructor <;> intro he <;> linear_combination he

/-- No solution away from truth, every new weight a solution at truth. -/
theorem singular (w w' : ℝ) : Teaches (1 / 2) 2 w w' ↔ w = 1 := by
  rw [teaches_iff]
  constructor <;> intro he <;> linarith

def implicitPass (w : ℝ) : ℝ := 1 - 9 / 5 * (w - 1)

/-- At the smaller step both rows admit a solution and the pass is unique. -/
theorem implicit_pass_iff (w w' : ℝ) :
    (∃ u, Teaches (2 / 5) 2 w u ∧ Teaches (2 / 5) 1 u w') ↔
      w' = implicitPass w := by
  simp only [teaches_iff, implicitPass]
  constructor
  · rintro ⟨u, hu, hw⟩
    linarith
  · intro hw
    exact ⟨1 - 3 * (w - 1), by ring, by linarith⟩

/-- Both claims on the right use the weight before the row. -/
def readStep (α h w : ℝ) : ℝ :=
  w + α * h * (1 + claim w (h - 1) - claim w h)

def readPass (w : ℝ) : ℝ := readStep (2 / 5) 1 (readStep (2 / 5) 2 w)

private theorem iterate_error {f : ℝ → ℝ} {m : ℝ}
    (hf : ∀ x, f x - 1 = m * (x - 1)) (w : ℝ) (n : ℕ) :
    f^[n] w - 1 = m ^ n * (w - 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', hf, ih, pow_succ]
    ring

theorem implicit_error (w : ℝ) (n : ℕ) :
    implicitPass^[n] w - 1 = (-9 / 5) ^ n * (w - 1) := by
  apply iterate_error
  intro x
  unfold implicitPass
  ring

theorem read_error (w : ℝ) (n : ℕ) :
    readPass^[n] w - 1 = (3 / 25) ^ n * (w - 1) := by
  apply iterate_error
  intro x
  unfold readPass readStep claim
  ring

#print axioms terminal
#print axioms realizable
#print axioms teaches_iff
#print axioms singular
#print axioms implicit_pass_iff
#print axioms implicit_error
#print axioms read_error

end
end ImplicitTeaching
