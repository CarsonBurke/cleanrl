import ResidualCredit

/-!
# What changes when different rows have different weights?

Weights may depend on the observed history before the command. The conditional
means remain under the actual course. The change of weight multiplies the level
error at the state where the new weight takes effect. This term can have either
sign. For a separate unweighted evaluation the comparison directions instead
get multiplied by the training weights.
-/

namespace WeightedCredit
noncomputable section
open Finset MemoryBill ResidualCredit
variable {Ω X : Type*} [Fintype Ω]

def mass (p : Ω → ℝ) (w : ℕ → Ω → ℝ) (t : ℕ) (i : Ω) : ℝ := p i * w t i

def jump (p : Ω → ℝ) (w e : ℕ → Ω → ℝ) (t : ℕ) : ℝ :=
  ∑ i, p i * (w (t+1) i - w t i) * e (t+1) i ^ 2

variable {p : Ω → ℝ} {w e : ℕ → Ω → ℝ} {x : ℕ → Ω → X}

private theorem step (hp : ∀ i, 0 ≤ p i) {t : ℕ} (hw : visible (x t) (w t))
    (he : visible (x t) (e t)) (h : Ω → ℝ) :
    let m := level p x e t
    let q := mass p w t
    sq q (err p x e t) + (sq q (e t) - sq q (e (t+1))) =
      sq q (fun i => e t i - h i) - sq q (fun i => e t i - h i - m i) +
        2 * dot q h m := by
  have hv : visible (x t) (fun i => 2 * w t i * (e t i - level p x e t i)) := by
    intro i j hij
    simp only [hw i j hij, he i j hij, predictable p x e t i j hij]
  have hz := orthog (e := e) hp hv
  dsimp only
  rw [← add_zero (_ + 2 * dot _ h (level p x e t)), ← hz]
  unfold ResidualCredit.sq dot
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by unfold err mass; ring

private theorem summation (p : Ω → ℝ) (w e : ℕ → Ω → ℝ) (n : ℕ) :
    ∑ t ∈ range (n+1), (sq (mass p w t) (e t) - sq (mass p w t) (e (t+1))) =
      sq (mass p w 0) (e 0) + (∑ t ∈ range n, jump p w e t) -
      sq (mass p w n) (e (n+1)) := by
  rw [sum_sub_distrib, sum_range_succ', sum_range_succ (fun t => sq (mass p w t) (e (t+1)))]
  have hj (t : ℕ) : jump p w e t =
      sq (mass p w (t+1)) (e (t+1)) - sq (mass p w t) (e (t+1)) := by
    unfold jump ResidualCredit.sq mass
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  simp_rw [hj]
  rw [sum_sub_distrib]
  ring

/-- Partial summation for predictable weights, retaining the fitting
moment and the boundary at both ends. -/
theorem compare (hp : ∀ i, 0 ≤ p i) (n : ℕ)
    (hw : ∀ t < n+1, visible (x t) (w t))
    (he : ∀ t < n+1, visible (x t) (e t)) (h : ℕ → Ω → ℝ) :
    (∑ t ∈ range (n+1), sq (mass p w t) (err p x e t)) +
        (sq (mass p w 0) (e 0) + (∑ t ∈ range n, jump p w e t) -
          sq (mass p w n) (e (n+1))) =
      (∑ t ∈ range (n+1), sq (mass p w t) (fun i => e t i - h t i)) -
      (∑ t ∈ range (n+1), sq (mass p w t) (fun i => e t i - h t i - level p x e t i)) +
      2 * ∑ t ∈ range (n+1), dot (mass p w t) (h t) (level p x e t) := by
  have a := sum_congr (s₁ := range (n+1)) rfl
    (fun t ht => step hp (hw t (mem_range.mp ht)) (he t (mem_range.mp ht)) (h t))
  rw [sum_add_distrib, summation, sum_add_distrib, sum_sub_distrib, ← mul_sum] at a
  exact a

/-- Rising weights give a nonnegative boundary at every rise. -/
theorem rising (hp : ∀ i, 0 ≤ p i) {n : ℕ}
    (hw : ∀ t < n+1, visible (x t) (w t))
    (pos : ∀ t < n+1, ∀ i, 0 ≤ w t i)
    (rise : ∀ t < n, ∀ i, w t i ≤ w (t+1) i)
    (he : ∀ t < n+1, visible (x t) (e t)) (terminal : ∀ i, e (n+1) i = 0)
    (h : ℕ → Ω → ℝ)
    (hm : ∑ t ∈ range (n+1), dot (mass p w t) (h t) (level p x e t) ≤ 0) :
    (∑ t ∈ range (n+1), sq (mass p w t) (err p x e t)) + sq (mass p w 0) (e 0) ≤
      ∑ t ∈ range (n+1), sq (mass p w t) (fun i => e t i - h t i) := by
  have a := compare hp n hw he h
  have hz : sq (mass p w n) (e (n+1)) = 0 := by simp [ResidualCredit.sq, terminal]
  have hj : 0 ≤ ∑ t ∈ range n, jump p w e t :=
    sum_nonneg fun t ht => sum_nonneg fun i _ =>
      mul_nonneg (mul_nonneg (hp i) (sub_nonneg.mpr (rise t (mem_range.mp ht) i)))
        (sq_nonneg _)
  have hr : 0 ≤ ∑ t ∈ range (n+1),
      sq (mass p w t) (fun i => e t i - h t i - level p x e t i) :=
    sum_nonneg fun t ht => sq_nonnegative
      (fun i => mul_nonneg (hp i) (pos t (mem_range.mp ht) i)) _
  linarith only [a, hz, hj, hr, hm]

/-- For a fixed unweighted evaluation it is the *space of tested errors*
that changes. This result does not require monotonicity. -/
theorem changed_tangent (hp : ∀ i, 0 ≤ p i) {n : ℕ}
    (he : ∀ t < n, visible (x t) (e t)) (terminal : ∀ i, e n i = 0)
    (h : ℕ → Ω → ℝ)
    (hm : ∑ t ∈ range n, dot (mass p w t) (h t) (level p x e t) ≤ 0) :
    C p x e n + sq p (e 0) ≤
      ∑ t ∈ range n, sq p (fun i => e t i - w t i * h t i) := by
  refine root_le hp he terminal (fun t i => w t i * h t i) ?_
  refine le_trans (le_of_eq (sum_congr rfl ?_)) hm
  intro t _
  unfold dot mass
  exact sum_congr rfl fun i _ => by ring

section ScaleExample

/-- Two equally frequent contexts with desired coefficients ±1 and the
same unresolved standard deviation s. After fitting a separate variance
per context the expected Gaussian score, up to constants, orders weights
w by this product of conditional mean square errors. -/
def product (s w : ℝ) := (s^2 + (1-w)^2) * (s^2 + (-1-w)^2)

def actLoss (w : ℝ) := ((1-w)^2 + (-1-w)^2) / 2

theorem profiled (s w : ℝ) :
    product s w = 4*s^2 + (w^2 - (1-s^2))^2 := by
  unfold product
  ring

theorem scale_minima {s : ℝ} (hs : s^2 < 1) (w : ℝ) :
    (∀ v, product s w ≤ product s v) ↔ w^2 = 1-s^2 := by
  constructor
  · intro h
    have a := h (Real.sqrt (1-s^2))
    rw [profiled, profiled, Real.sq_sqrt (sub_nonneg.mpr hs.le)] at a
    have b : (w^2 - (1-s^2))^2 = 0 := by nlinarith [sq_nonneg (w^2 - (1-s^2))]
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp b)
  · intro h v
    rw [profiled, profiled, h, sub_self, zero_pow (by decide : 2 ≠ 0), add_zero]
    exact le_add_of_nonneg_right (sq_nonneg _)

theorem scale_hurts {s w : ℝ} (hs : s^2 < 1) (best : ∀ v, product s w ≤ product s v) :
    actLoss w = 2 - s^2 ∧ actLoss 0 < actLoss w := by
  have h := (scale_minima hs w).mp best
  unfold actLoss
  constructor <;> nlinarith

end ScaleExample

/-- `u` is a centred act test, possibly multiplied by a predictable weight.
Its effect on a row is carried by the sum strictly before that row. -/
def priorTests (u : ℕ → Ω → ℝ) (t : ℕ) (i : Ω) : ℝ :=
  ∑ j ∈ range t, u j i

theorem trace (hp : ∀ i, 0 ≤ p i) (n : ℕ) (u : ℕ → Ω → ℝ)
    (he : ∀ t < n, visible (x t) (e t)) (terminal : ∀ i, e n i = 0)
    (centred : ∀ t < n, ∀ f, visible (x t) f → dot p (u t) f = 0)
    (past : ∀ t < n, visible (x t) (priorTests u t)) :
    ∑ t ∈ range n, dot p (u t) (err p x e t) =
      -(∑ t ∈ range n, dot p (priorTests u t) (level p x e t)) := by
  let b := fun t => dot p (priorTests u t) (e t)
  have one (t : ℕ) (ht : t ∈ range n) :
      dot p (u t) (err p x e t) + dot p (priorTests u t) (level p x e t) =
        -(b (t+1) - b t) := by
    have lt := mem_range.mp ht
    have hf : visible (x t) (fun i => e t i - level p x e t i) := by
      intro i j hij
      simp only [he t lt i j hij, predictable p x e t i j hij]
    have hz : dot p (u t) (fun i => e t i - level p x e t i) -
        dot p (err p x e t) (priorTests u t) = 0 := by
      rw [centred t lt _ hf, orthog hp (past t lt), sub_zero]
    rw [← add_zero (-(b (t+1) - b t)), ← hz]
    unfold b dot
    simp only [← sum_add_distrib, ← sum_sub_distrib, ← sum_neg_distrib]
    refine sum_congr rfl fun i _ => ?_
    unfold err priorTests
    rw [sum_range_succ]
    ring
  have h := sum_congr rfl one
  rw [sum_add_distrib, sum_neg_distrib, sum_range_sub] at h
  have hn : b n = 0 := by simp [b, dot, terminal]
  have h₀ : b 0 = 0 := by simp [b, dot, priorTests]
  rw [hn, h₀, sub_zero, neg_zero] at h
  exact eq_neg_of_add_eq_zero_left h

end
end WeightedCredit

#print axioms WeightedCredit.compare
#print axioms WeightedCredit.rising
#print axioms WeightedCredit.changed_tangent
#print axioms WeightedCredit.scale_minima
#print axioms WeightedCredit.scale_hurts
#print axioms WeightedCredit.trace
