import MemoryBill

/-!
# Act prediction from signed one-step residuals

A finite outcome includes the entire recorded stretch. x j is the
history before command j, and z is a scalar score of the first command.
The only timing requirement on the history is that the later prefixes
reveal the score and the initial prefix. There is no assumption that
the functions q represent the value. Future command averages use
the given course law. A different continuation changes that law.

The pre-act forecast and the function used to remove fluctuations of
the score mark play different roles. The population projection on both
splits exactly. On an individual record the one-step residuals vanish
when the deterministic row equations are met. The finite-record
guarantee fails for an unrestricted misspecification, see LuckBarrier.
-/

namespace SignedRows
noncomputable section
open Finset MemoryBill

variable {Ω X : Type*} [Fintype Ω]

structure Record (Ω X : Type*) where
  n : ℕ
  p : Ω → ℝ
  x : ℕ → Ω → X
  z : Ω → ℝ
  r : ℕ → Ω → ℝ
  nn : ∀ i, 0 ≤ p i
  keeps : ∀ j < n, ∀ i l, x (j+1) i = x (j+1) l → x 0 i = x 0 l ∧ z i = z l

namespace Record
variable (D : Record Ω X)

def luck (i : Ω) := D.z i * ∑ j ∈ range D.n, D.r j i
def target := mean D.p D.luck (D.x 0)
def effect (q : ℕ → Ω → ℝ) := mean D.p (fun i => D.z i * q 0 i) (D.x 0)
def miss (q : ℕ → Ω → ℝ) (j : ℕ) (i : Ω) :=
  D.r j i + mean D.p (q (j+1)) (D.x (j+1)) i - q j i
def tail (q : ℕ → Ω → ℝ) (i : Ω) := ∑ j ∈ range D.n, D.miss q j i
def mark (q : ℕ → Ω → ℝ) (i : Ω) := D.effect q i + D.z i * D.tail q i

def Terminal (q : ℕ → Ω → ℝ) := ∀ i, q D.n i = 0

theorem mark_zero : D.mark (fun _ _ => 0) = D.luck := by
  funext i
  simp [mark, tail, effect, miss, mean, luck]

theorem target_visible : visible (D.x 0) D.target := visible_mean _ _ _
theorem effect_visible (q : ℕ → Ω → ℝ) : visible (D.x 0) (D.effect q) := visible_mean _ _ _

variable {q : ℕ → Ω → ℝ} {v : Ω → ℝ}

theorem tel (hq : D.Terminal q) (i : Ω) :
    D.tail q i = (∑ j ∈ range D.n, D.r j i) - q 0 i -
      ∑ j ∈ range D.n, (q (j+1) i - mean D.p (q (j+1)) (D.x (j+1)) i) := by
  unfold tail miss
  have he := sum_range_sub (fun j => q j i) D.n
  rw [hq, sum_sub_distrib] at he
  simp only [sum_sub_distrib, sum_add_distrib]
  linarith

theorem later_zero (hv : visible (D.x 0) v) :
    ∑ i, D.p i *
      (∑ j ∈ range D.n, (q (j+1) i - mean D.p (q (j+1)) (D.x (j+1)) i)) *
      (D.z i * v i) = 0 := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_eq_zero fun j hj => orthogonal D.nn (q (j+1)) (x := D.x (j+1))
    (v := fun i => D.z i * v i) ?_
  intro i l he
  obtain ⟨hx,hz⟩ := D.keeps j (mem_range.mp hj) i l he
  exact congrArg₂ (· * ·) hz (hv i l hx)

/-- The act error is exactly a signed test of the row residuals. -/
theorem signed (hq : D.Terminal q) (hv : visible (D.x 0) v) :
    ∑ i, D.p i * (D.z i * D.tail q i) * v i =
      ∑ i, D.p i * (D.target i - D.effect q i) * v i := by
  have hl := orthogonal D.nn D.luck hv
  have hc := orthogonal D.nn (fun i => D.z i * q 0 i) hv
  have hf := D.later_zero (q := q) hv
  calc
    _ = (∑ i, D.p i * (D.target i - D.effect q i) * v i) +
        (∑ i, D.p i * (D.luck i - D.target i) * v i) -
        (∑ i, D.p i * (D.z i * q 0 i - D.effect q i) * v i) -
        ∑ i, D.p i *
          (∑ j ∈ range D.n, (q (j+1) i - mean D.p (q (j+1)) (D.x (j+1)) i)) *
          (D.z i * v i) := by
      rw [← sum_add_distrib, ← sum_sub_distrib, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      rw [D.tel hq, luck]
      ring
    _ = _ := by rw [hf, sub_zero]; unfold effect target; rw [hl, hc]; ring

/-- A directional quadratic identity for the pre-act forecast alone.
For a linear class, substitute the effect of a parameter increment for
v. The last term is the entire first-order change, including its sign. -/
theorem move (hq : D.Terminal q) (hv : visible (D.x 0) v) :
    cost D.p D.target (fun i => D.effect q i + v i) =
      cost D.p D.target (D.effect q) + cost D.p v 0 -
      2 * ∑ i, D.p i * (D.z i * D.tail q i) * v i := by
  rw [D.signed hq hv]
  unfold cost
  rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by simp only [Pi.zero_apply]; ring

theorem unbiased (hq : D.Terminal q) (hv : visible (D.x 0) v) :
    ∑ i, D.p i * (D.mark q i - D.target i) * v i = 0 := by
  have he := sub_eq_zero.mpr (D.signed hq hv)
  rw [← sum_sub_distrib] at he
  refine Eq.trans (sum_congr rfl ?_) he
  intro i _
  rw [mark]
  ring

/-- The joint least squares objective splits into two costs. A good
control for the label need not be a good pre-act predictor. -/
theorem split (hq : D.Terminal q) (hv : visible (D.x 0) v) :
    cost D.p (D.mark q) v =
    cost D.p (D.mark q) D.target + cost D.p D.target v := by
  have hj : visible (D.x 0) (fun i => 2 * (D.target i - v i)) := by
    intro i j h
    simp only [D.target_visible i j h, hv i j h]
  have he := D.unbiased hq hj
  unfold cost
  conv_rhs => rw [← add_zero (_ + _), ← he]
  rw [← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- Comparing second moments of corrected marks compares their
squared errors about the true effect, which is unavailable in a row.
This is a population assertion for a frozen correction. -/
theorem vs_raw (hq : D.Terminal q) :
    cost D.p (D.mark q) 0 - cost D.p D.luck 0 =
      cost D.p (D.mark q) D.target - cost D.p D.luck D.target := by
  have hv : visible (D.x 0) (0 : Ω → ℝ) := fun _ _ _ => rfl
  rw [D.split hq hv, projection D.nn D.luck hv]
  unfold target
  ring

/-- Every exactly represented deterministic equation kills its own
sample residual. There is no remaining noise in the corrected label
conditional on the initial prefix. -/
theorem exact (hq : D.Terminal q) (hm : ∀ j < D.n, ∀ i, D.miss q j i = 0) :
    D.mark q = D.effect q ∧ cost D.p (D.effect q) D.target = 0 := by
  have he : D.mark q = D.effect q := by
    funext i
    have hz : D.tail q i = 0 := sum_eq_zero fun j hj => hm j (mem_range.mp hj) i
    rw [mark, hz, mul_zero, add_zero]
  have hv : visible (D.x 0) (fun i => D.effect q i - D.target i) := by
    intro i j h
    simp only [D.effect_visible q i j h, D.target_visible i j h]
  have hb := D.unbiased hq hv
  rw [he] at hb
  refine ⟨he, Eq.trans (sum_congr rfl ?_) hb⟩
  intro i _
  ring

end Record
end
end SignedRows

#print axioms SignedRows.Record.mark_zero
#print axioms SignedRows.Record.signed
#print axioms SignedRows.Record.move
#print axioms SignedRows.Record.unbiased
#print axioms SignedRows.Record.split
#print axioms SignedRows.Record.vs_raw
#print axioms SignedRows.Record.exact
