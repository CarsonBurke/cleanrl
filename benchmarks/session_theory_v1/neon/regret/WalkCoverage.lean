import Mathlib.Tactic

/-!
# A contrast bound along the learner's own walk

Use the finite probability space of the learner's entire record. W t
is the likelihood ratio of a comparison course through its first t
actions. The proof uses only its mass, its upper bound and preservation
of the expectation of each pre-action claim when the ratio advances.
No likelihood ratio has to be available to choose an action.

A row error may be the realised temporal difference or its conditional
mean up through the action. They have the same pairing with W (t+1) - 1.
-/

open Finset
namespace WalkCoverage
noncomputable section

variable {Ω : Type*} [Fintype Ω]

def avg (p f : Ω → ℝ) := ∑ i, p i * f i

lemma transfer {p w : Ω → ℝ} {C : ℝ}
    (hp : ∀ i, 0 ≤ p i) (hm : ∑ i, p i = 1) (hw : ∀ i, 0 ≤ w i)
    (hc : ∀ i, w i ≤ C) (hone : avg p w = 1) (e : Ω → ℝ) :
    avg p (fun i => (w i - 1) * e i) ≤
      Real.sqrt (C - 1) * Real.sqrt (avg p fun i => e i ^ 2) := by
  have energy : avg p (fun i => (w i - 1) ^ 2) ≤ C - 1 := by
    calc
      _ ≤ ∑ i, ((C - 2) * (p i * w i) + p i) := by
        refine sum_le_sum fun i _ => ?_
        nlinarith only [mul_nonneg (hp i) (mul_nonneg (hw i) (sub_nonneg.mpr (hc i)))]
      _ = _ := by rw [sum_add_distrib, ← mul_sum, hm, ← avg, hone]; ring
  have sq (f : Ω → ℝ) : ∑ i, (Real.sqrt (p i) * f i)^2 = avg p (fun i => f i^2) := by
    simp only [avg, mul_pow, Real.sq_sqrt (hp _)]
  have h := sum_mul_sq_le_sq_mul_sq univ (fun i => Real.sqrt (p i) * (w i - 1))
    (fun i => Real.sqrt (p i) * e i)
  have hi (i : Ω) : Real.sqrt (p i) * (w i - 1) * (Real.sqrt (p i) * e i) =
      p i * ((w i - 1) * e i) := by rw [mul_mul_mul_comm, Real.mul_self_sqrt (hp _)]
  simp_rw [hi] at h
  rw [sq (fun i => w i - 1), sq e] at h
  have nonneg (f : Ω → ℝ) : 0 ≤ avg p (fun i => f i^2) :=
    sum_nonneg fun i _ => mul_nonneg (hp _) (sq_nonneg _)
  have hh := h.trans (mul_le_mul_of_nonneg_right energy (nonneg e))
  have hC := (nonneg (fun i => w i - 1)).trans energy
  apply le_trans (le_abs_self _)
  rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul hC]
  exact Real.sqrt_le_sqrt hh

variable (p : Ω → ℝ) (W V Q r : ℕ → Ω → ℝ)

def gap (t : ℕ) (i : Ω) := V t i - Q t i
def miss (t : ℕ) (i : Ω) := r t i + V (t+1) i - Q t i

def paidDifference (N : ℕ) :=
  ∑ t ∈ range N, avg p fun i => (W (t+1) i - 1) * r t i

/-- Exactly the two moment conditions on a prefix density used in the identity. -/
structure Aligned (N : ℕ) (e : ℕ → Ω → ℝ) : Prop where
  start : ∀ i, W 0 i = 1
  terminal : ∀ i, V N i = 0
  pre : ∀ t < N, avg p (fun i => W (t+1) i * V t i) = avg p (fun i => W t i * V t i)
  residual : ∀ t < N, avg p (fun i => (W (t+1) i - 1) * e t i) =
    avg p (fun i => (W (t+1) i - 1) * miss V Q r t i)

variable {p W V Q r} {N : ℕ} {e : ℕ → Ω → ℝ}

theorem Aligned.identity (h : Aligned p W V Q r N e) :
    paidDifference p W r N = ∑ t ∈ range N,
      (avg p (fun i => (1 - W (t+1) i) * gap V Q t i) +
        avg p (fun i => (W (t+1) i - 1) * e t i)) := by
  let E (t : ℕ) := avg p fun i => (W t i - 1) * V t i
  have step (t : ℕ) (ht : t ∈ range N) :
      avg p (fun i => (1 - W (t+1) i) * gap V Q t i) +
        avg p (fun i => (W (t+1) i - 1) * e t i) =
        avg p (fun i => (W (t+1) i - 1) * r t i) + (E (t+1) - E t) := by
    rw [h.residual t (mem_range.mp ht)]
    have a := h.pre t (mem_range.mp ht)
    unfold avg at a
    simp only [E, avg, gap, miss, mul_add, mul_sub, sub_mul, one_mul, sum_add_distrib, sum_sub_distrib]
    linarith
  rw [sum_congr rfl step, sum_add_distrib, sum_range_sub E]
  simp [E, avg, h.start, h.terminal, paidDifference]

/-- If every chosen action has chance at least 1/c, each further step
can multiply the comparison density by at most c. -/
theorem Aligned.bound (h : Aligned p W V Q r N e)
    (hp : ∀ i, 0 ≤ p i) (hm : ∑ i, p i = 1) (hw : ∀ t i, 0 ≤ W t i)
    (hone : ∀ t ≤ N, avg p (W t) = 1)
    {c : ℝ} (hc : 0 ≤ c) (step : ∀ t < N, ∀ i, W (t+1) i ≤ W t i * c)
    (hg : ∀ t < N, ∀ i, Q t i ≤ V t i) :
    paidDifference p W r N ≤ ∑ t ∈ range N,
      (avg p (gap V Q t) +
        Real.sqrt (c^(t+1) - 1) * Real.sqrt (avg p fun i => e t i ^ 2)) := by
  have dom (t : ℕ) (ht : t ≤ N) (i : Ω) : W t i ≤ c^t := by
    induction t with
    | zero => simp [h.start]
    | succ t ih =>
      rw [pow_succ]
      exact (step t ht i).trans (mul_le_mul_of_nonneg_right (ih (by omega)) hc)
  rw [h.identity]
  refine sum_le_sum fun t ht => ?_
  have lt := mem_range.mp ht
  refine add_le_add ?_ (transfer hp hm (hw (t+1)) (dom (t+1) lt) (hone (t+1) lt) (e t))
  refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hp i)
  exact mul_le_of_le_one_left (sub_nonneg.mpr (hg t lt i)) (sub_le_self _ (hw ..))

#print axioms Aligned.identity
#print axioms Aligned.bound

end
end WalkCoverage
