import Mathlib.Tactic
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.LinearAlgebra.Matrix.Symmetric

/-!
# What survives a self-made target?

This file proves the pathwise projected equation and the off-space
cross product. It also evaluates the two-type example of
SelfMadeTargets.md including both tangent signs, the limiting miss,
and the price relative to every rank-one space.
-/

open Matrix

namespace SelfTarget

noncomputable section

section MatrixFacts

variable {m d : Type*} [Fintype m]
variable (P : Matrix m m ℝ) (r V : Matrix m d ℝ)

/-- Applying the held projector after the target keeps the correct
part of the answer. The assertion is simultaneous for all columns. -/
theorem projected (hid : P * P = P) :
    P * (r + P * V) = P * (r + V) := by
  rw [Matrix.mul_add, ← Matrix.mul_assoc, hid, Matrix.mul_add]

variable [DecidableEq m]

/-- The omitted side of the target contains immediate pay only. -/
theorem omitted (hid : P * P = P) :
    (1 - P) * (r + P * V) = (1 - P) * r := by
  rw [Matrix.mul_add, ← Matrix.mul_assoc, Matrix.sub_mul 1 P P, Matrix.one_mul, hid]
  simp

/-- The exact off-space product in a one-turn subspace lesson. -/
theorem cross [Fintype d] (hid : P * P = P) (hs : Pᵀ = P) :
    (1 - P) * ((r + P * V) * (r + P * V)ᵀ) * P =
      (1 - P) * (r * (r + V)ᵀ) * P := by
  have h := congrArg Matrix.transpose (projected P r V hid)
  rw [transpose_mul, transpose_mul P (r + V), hs] at h
  rw [← Matrix.mul_assoc (1 - P) (r + P * V), omitted P r V hid,
      ← Matrix.mul_assoc (1 - P) r, Matrix.mul_assoc, Matrix.mul_assoc _ (r + V)ᵀ, h]

end MatrixFacts

/-! ## Two kinds of answer

Each type occurs with probability 1/2. A first type pays (a,0)
on its only row. A second pays (0,0) then (0,1). The fair common
sign factors out of every square. The orthonormal frame is (x,y)
and the tangent (-y,x). All gains are summed per episode.
-/

abbrev Pair := ℝ × ℝ

def along (x y : ℝ) (v : Pair) := x * v.1 + y * v.2

def across (x y : ℝ) (v : Pair) := -y * v.1 + x * v.2

def project (x y : ℝ) (v : Pair) : Pair := (x * along x y v, y * along x y v)

def tangent (x y : ℝ) (v : Pair) := across x y v * along x y v

def square (v : Pair) := v.1 ^ 2 + v.2 ^ 2

def lost (x y : ℝ) (v : Pair) := square (v - project x y v) / 2

def episode (a : ℝ) (pending : Pair) (read : Pair → ℝ) :=
  (read (a, 0) + read pending + read (0, 1)) / 2

theorem opposite_tangents (a x y : ℝ) (ha : a^2 = 3/2) :
    episode a (project x y (0, 1)) (tangent x y) = -(x*y)/4 ∧
    episode a (0, 1) (tangent x y) = x*y/4 := by
  simp only [episode, project, tangent, across, along]
  constructor <;> linear_combination -(x*y/2)*ha

theorem optimal_at_self (a x y : ℝ) (ha : a^2 = 3/2) (h : x^2 + y^2 = 1) :
    episode a (0, 0) (lost x y) = 1/4 + y^2/8 ∧
    episode a (0, 1) (lost x y) = 3/8 + x^2/8 := by
  have hs : ∀ v : Pair, lost x y v = (square v - (along x y v)^2) / 2 := by
    rintro ⟨b,c⟩
    simp only [lost, square, project, along, Prod.fst_sub, Prod.snd_sub]
    linear_combination ((x*b + y*c)^2/2) * h
  simp only [episode, hs, square, along]
  constructor
  · linear_combination ((1-x^2)/4)*ha - (3/8)*h
  · linear_combination ((1-x^2)/4)*ha - (1/2)*h

theorem first_is_wrong (a : ℝ) (ha : a^2 = 3/2) :
    let answers := episode a (0, 1)
    let boot := episode a (project 1 0 (0, 1))
    (∀ x y : ℝ, x^2 + y^2 = 1 →
      boot (lost 1 0) ≤ boot (lost x y) ∧
      answers (lost 0 1) ≤ answers (lost x y)) ∧
    answers (lost 1 0) - answers (lost 0 1) = 1/8 ∧
    (∀ v : Pair, project 1 0 (project 1 0 v) = project 1 0 v) := by
  have hb : project 1 0 (0, 1) = (0, 0) := by simp [project, along]
  have h₁ := optimal_at_self a 1 0 ha (by norm_num)
  have h₂ := optimal_at_self a 0 1 ha (by norm_num)
  dsimp only
  rw [hb]
  refine ⟨?_, ?_, ?_⟩
  · intro x y hx
    have hu := optimal_at_self a x y ha hx
    rw [hu.1, hu.2, h₁.1, h₂.2]
    constructor <;> nlinarith [sq_nonneg x, sq_nonneg y]
  · rw [h₁.2, h₂.2]
    norm_num
  · intro v
    simp [project, along]

end

end SelfTarget

#print axioms SelfTarget.projected
#print axioms SelfTarget.omitted
#print axioms SelfTarget.cross
#print axioms SelfTarget.opposite_tangents
#print axioms SelfTarget.optimal_at_self
#print axioms SelfTarget.first_is_wrong
