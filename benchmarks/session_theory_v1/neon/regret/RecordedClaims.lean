import ChangingClaims

/-!
# What one record measures when claims change

The issued total at t, the reading at the successor with the old weights, and
the issued total at t+1 are three different numbers. On a single record the
middle reading cancels, even if the forecaster is wrong. This calculation
requires no assumption of calibration or independence across rows.
-/

open Finset SelfBootstrapRegret SelfBootstrapRegret.EpisodicBayesModel

namespace RecordedClaims
noncomputable section

/-- A row's miss at the weights which chose the action. -/
def miss (pay issued held : ℕ → ℝ) (t : ℕ) := pay t + held t - issued t

/-- A revision is evaluated at a fixed successor. -/
def revision (issued held : ℕ → ℝ) (t : ℕ) := issued (t+1) - held t

theorem record_sum (L : ℕ) (pay issued held : ℕ → ℝ) :
    ∑ t ∈ range L, (miss pay issued held t + revision issued held t) =
      ∑ t ∈ range L, pay t + (issued L - issued 0) := by
  have row (t : ℕ) :
      miss pay issued held t + revision issued held t =
        pay t + (issued (t+1) - issued t) := by
    unfold miss revision
    ring
  simp only [row, sum_add_distrib, sum_range_sub]

/-- Pay remaining on a recorded suffix can use any old-weight successor read.
The anchored equality is pathwise, including suffixes selected after recording.
This fact alone gives no unbiased estimate for a selected suffix. -/
theorem recorded_pay (L k : ℕ) (pay issued held : ℕ → ℝ) (hz : issued (k+L) = 0) :
    (∑ t ∈ range L, pay (k+t)) - issued k =
      ∑ t ∈ range L, (miss pay issued held (k+t) + revision issued held (k+t)) := by
  have h := record_sum L (fun t => pay (k+t)) (fun t => issued (k+t)) (fun t => held (k+t))
  simp only [miss, revision, ← Nat.add_assoc, hz, Nat.add_zero, zero_sub] at h ⊢
  rw [h, sub_eq_add_neg]

/-- A different intermediate read redistributes the two labels with no change
to the issued totals. This holds for a fixed record, not necessarily for the
actions a new forecaster would have taken. -/
theorem redistribute (pay issued held u : ℕ → ℝ) (t : ℕ) :
    miss pay issued (held + u) t = miss pay issued held t + u t ∧
    revision issued (held + u) t = revision issued held t - u t := by
  simp only [miss, revision, Pi.add_apply]
  constructor <;> ring

/-- The components of the post-write contrast are read at the same initial
weights and belief. Adding the revision contrast again would count it twice. -/
theorem act_contrast {Ω X O S : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O] [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    (M : EpisodicBayesModel Ω X O) (A : ClaimProcess Ω X O S)
    (k : ℕ) (b : Belief Ω) (w : S) (x y : X) :
    A.postQ M k b w x - A.postQ M k b w y =
      (M.Qhat (A.claim w) k b x - M.Qhat (A.claim w) k b y) +
      (A.revision M k b w x - A.revision M k b w y) := by
  rw [A.postQ_eq, A.postQ_eq]
  ring

/-- If the corrected row errors are orthogonal to the previous accumulated
error (in particular, under conditional calibration), their squared sizes
have exactly the budget of the initial forecast's squared error. The weights
p range over whole records. No independence assumption is used. -/
theorem square_budget {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (pay issued held : Ω → ℕ → ℝ) (L : ℕ) (hz : ∀ i, issued i L = 0)
    (orth : ∀ t < L,
      ∑ i, p i * ((∑ j ∈ range t, pay i j) + (issued i t - issued i 0)) *
        (miss (pay i) (issued i) (held i) t + revision (issued i) (held i) t) = 0) :
    (∑ t ∈ range L, ∑ i, p i *
      (miss (pay i) (issued i) (held i) t + revision (issued i) (held i) t)^2) =
      ∑ i, p i * ((∑ t ∈ range L, pay i t) - issued i 0)^2 := by
  let acc (t : ℕ) (i : Ω) := (∑ j ∈ range t, pay i j) + (issued i t - issued i 0)
  let err (t : ℕ) (i : Ω) := miss (pay i) (issued i) (held i) t + revision (issued i) (held i) t
  let energy (t : ℕ) := ∑ i, p i * acc t i ^ 2
  have step (t : ℕ) (ht : t < L) : (∑ i, p i * err t i ^ 2) = energy (t+1) - energy t := by
    have h : ∑ i, p i * acc t i * err t i = 0 := orth t ht
    calc
      _ = (∑ i, p i * err t i ^ 2) + 2 * ∑ i, p i * acc t i * err t i := by rw [h]; ring
      _ = energy (t+1) - energy t := by
        unfold energy
        rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
        refine sum_congr rfl fun i _ => ?_
        have ha : acc (t+1) i = acc t i + err t i := by
          simp only [acc, err, miss, revision, sum_range_succ]
          ring
        rw [ha]; ring
  calc
    _ = ∑ t ∈ range L, (energy (t+1) - energy t) :=
      sum_congr rfl fun t ht => step t (mem_range.mp ht)
    _ = _ := by
      rw [sum_range_sub]
      simp [energy, acc, hz, sub_eq_add_neg]

#print axioms record_sum
#print axioms recorded_pay
#print axioms redistribute
#print axioms act_contrast
#print axioms square_budget
end
end RecordedClaims
