import ChangingClaims
import RegretPrice

/-!
# Long regret from the short action gaps of any learner

Fix any positive comparison length j. On every visited row, compare the
chosen action with the best one for the shorter of j and the remaining
life, giving both the *best* short continuation. Those gaps enter with
coefficient one. Two nonnegative deductions give the exact identity.

The learner may carry arbitrary weights and update them after every
observation. The comparison length is an index in the theorem.
Neither the write nor the choices are required to know j or the gaps.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess

noncomputable section
open ChoiceBill

variable {Ω X O S : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  (A : ClaimProcess Ω X O S) (M : EpisodicBayesModel Ω X O)

/-- Whole-life shortfall against an agent told the world at birth. -/
def regret (h : ℕ) (b : Belief Ω) (w : S) :=
  (h : ℝ) * M.bestWorldPay b - A.earned M h b w

lemma written_add (k : ℕ) (b : Belief Ω) (w : S) (x : X)
    (f g : Belief Ω → S → ℝ) :
    A.written M k b w x (fun c u => f c u + g c u) =
      A.written M k b w x f + A.written M k b w x g := by
  simp only [written, mul_add, sum_add_distrib]

lemma written_mono {f g : Belief Ω → S → ℝ} (h : ∀ c u, f c u ≤ g c u)
    (k : ℕ) (b : Belief Ω) (w : S) (x : X) :
    A.written M k b w x f ≤ A.written M k b w x g :=
  sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (h _ _) (M.obsProb_nonneg b x o)

lemma tally_mono {f g : ℕ → Belief Ω → S → ℝ} (h : ∀ k c u, f k c u ≤ g k c u) :
    ∀ L b w, A.tally M f L b w ≤ A.tally M g L b w
  | 0, _, _ => le_rfl
  | k+1, b, w =>
      add_le_add (h k b w) (A.written_mono M (tally_mono h k) k b w (A.choose w k b))

lemma tally_zero : ∀ L b w, A.tally M (fun _ _ _ => 0) L b w = 0
  | 0, _, _ => rfl
  | k+1, b, w => by
      rw [tally, zero_add]
      unfold written
      exact sum_eq_zero fun o _ => by rw [tally_zero k, mul_zero]

lemma tally_add (f g : ℕ → Belief Ω → S → ℝ) :
    ∀ L b w, A.tally M (fun k c u => f k c u + g k c u) L b w =
      A.tally M f L b w + A.tally M g L b w
  | 0, b, w => by simp [tally]
  | k+1, b, w => by
      have hi := funext fun c => funext fun u => tally_add f g k c u
      rw [tally, tally, tally, hi, written_add]
      ring

lemma regret_succ (k : ℕ) (b : Belief Ω) (w : S) :
    A.regret M (k+1) b w = M.bestWorldPay b - M.meanPay b (A.choose w k b) +
      A.written M k b w (A.choose w k b) (A.regret M k) := by
  have he : A.written M k b w (A.choose w k b) (A.regret M k) =
      k * M.bestWorldPay b - A.written M k b w (A.choose w k b) (A.earned M k) := by
    simp only [written, regret, mul_sub, sum_sub_distrib,
      mul_left_comm (M.obsProb b (A.choose w k b) _) (k : ℝ), ← mul_sum, M.bestWorldPay_martingale]
  rw [he, regret, Nat.cast_succ]
  unfold earned
  rw [tally]
  ring

/-- At a row with k episodes after it the short problem has min j (k+1) episodes. -/
def shortGap (j k : ℕ) (b : Belief Ω) (w : S) :=
  gap M (min (j-1) k) b (A.choose w k b)

/-- Extend the average regret of the j-episode problem to all longer clocks. -/
def allowance (j h : ℕ) (b : Belief Ω) :=
  if h ≤ j then M.bayesRegret h b else (h : ℝ) / j * M.bayesRegret j b

/-- Amount by which the grant for j−1 falls short of the true regret at j−1. -/
def bend (j : ℕ) (b : Belief Ω) :=
  M.bayesRegret (j-1) b - ((j-1 : ℕ) : ℝ) / j * M.bayesRegret j b

lemma bend_nonneg {j : ℕ} (hj : 1 ≤ j) (b : Belief Ω) : 0 ≤ bend M j b := by
  by_cases he : j = 1
  · simp [bend, he, M.bayesRegret_zero]
  have hr := M.perStep_bayesRegret_antitone b (L₁ := j-1) (L₂ := j) (by omega) (by omega)
  have hp : 0 < ((j-1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < j-1)
  rw [bend, sub_nonneg]
  have hs := (le_div_iff₀ hp).mp hr
  exact le_trans (le_of_eq (by ring)) hs

/-- Information and concavity in length both lower the bill. -/
def deduction (j k : ℕ) (b : Belief Ω) (w : S) :=
  if k < j then 0 else
    (((k+1 : ℕ) : ℝ) - j) / j * saving M j b (A.choose w k b) +
      M.after (bend M j) b (A.choose w k b)

lemma deduction_nonneg {j : ℕ} (hj : 1 ≤ j) (k : ℕ) (b : Belief Ω) (w : S) :
    0 ≤ A.deduction M j k b w := by
  rw [deduction]
  split_ifs with hk
  · exact le_rfl
  · have h : (j : ℝ) ≤ ((k+1 : ℕ) : ℝ) := by exact_mod_cast (by omega : j ≤ k+1)
    have hb := M.after_mono (fun c => bend_nonneg M hj c) b (A.choose w k b)
    rw [M.after_const] at hb
    exact add_nonneg (mul_nonneg (div_nonneg (sub_nonneg.mpr h) (by positivity))
      (saving_nonneg M _ _ _)) hb

lemma allowance_long {j h : ℕ} (hj : 1 ≤ j) (hh : j ≤ h) (b : Belief Ω) :
    allowance M j h b = (h : ℝ) / j * M.bayesRegret j b := by
  rcases hh.eq_or_lt with he | he
  · subst h
    have hz : (j : ℝ) ≠ 0 := by positivity
    simp [allowance, div_self hz]
  · rw [allowance, ite_eq_right (not_le.mpr he)]

private lemma after_scale (a : ℝ) (f : Belief Ω → ℝ) (b : Belief Ω) (x : X) :
    M.after (fun c => a * f c) b x = a * M.after f b x := by
  unfold after
  rw [mul_sum]
  exact sum_congr rfl fun o _ => by ring

/-- The exact rowwise charge, in regret units. -/
theorem short_step {j : ℕ} (hj : 1 ≤ j) (k : ℕ) (b : Belief Ω) (w : S) :
    M.bestWorldPay b - M.meanPay b (A.choose w k b) =
      allowance M j (k+1) b - M.after (allowance M j k) b (A.choose w k b) +
        A.shortGap M j k b w - A.deduction M j k b w := by
  rw [shortGap, regret_three M (min (j-1) k), saving, clock, deduction]
  by_cases hk : k < j
  · have he : allowance M j k = M.bayesRegret k := by
      funext c; rw [allowance, ite_eq_left hk.le]
    rw [ite_eq_left hk, min_eq_right (by omega : k ≤ j-1), he, allowance, ite_eq_left (Nat.succ_le_of_lt hk)]
    ring
  · have hl := le_of_not_gt hk
    have he := funext (allowance_long M hj hl)
    have hb : M.after (bend M j) b (A.choose w k b) =
        M.after (M.bayesRegret (j-1)) b (A.choose w k b) -
        ((j-1 : ℕ) : ℝ) / j * M.after (M.bayesRegret j) b (A.choose w k b) := by
      unfold bend
      rw [M.after_sub, after_scale]
    rw [ite_eq_right hk, min_eq_left (by omega : j-1 ≤ k), Nat.sub_add_cancel hj, hb, he,
      after_scale, allowance_long M hj (by omega : j ≤ k+1), saving,
      Nat.cast_sub hj, Nat.cast_one, Nat.cast_succ]
    have hj' : (j : ℝ) ≠ 0 := by positivity
    field_simp
    ring

/-- **Exact short-to-long identity.** The same learner is executed throughout. -/
theorem short_regret_eq {j : ℕ} (hj : 1 ≤ j) :
    ∀ L b w, A.regret M L b w =
      allowance M j L b + A.tally M (A.shortGap M j) L b w -
        A.tally M (A.deduction M j) L b w
  | 0, b, w => by simp [regret, earned, tally, allowance, M.bayesRegret_zero]
  | k+1, b, w => by
      have ih := funext fun c => funext fun u => short_regret_eq hj k c u
      have he : A.written M k b w (A.choose w k b) (fun c _ => allowance M j k c) =
          M.after (allowance M j k) b (A.choose w k b) := rfl
      rw [A.regret_succ, A.short_step M hj, ih, A.written_sub, A.written_add,
          he, tally, tally]
      ring

/-- **Coefficient one.** For every j between one and the actual life length,
only optimal j-episode gaps of the learner's own decisions appear. -/
theorem short_regret_le {j L : ℕ} (hj : 1 ≤ j) (hL : j ≤ L) (b : Belief Ω) (w : S) :
    A.regret M L b w ≤ (L : ℝ) / j * M.bayesRegret j b +
      A.tally M (A.shortGap M j) L b w := by
  have hd := A.tally_mono M (fun k c u => A.deduction_nonneg M hj k c u) L b w
  rw [A.tally_zero] at hd
  rw [A.short_regret_eq M hj, allowance_long M hj hL]
  exact sub_le_self _ hd

#print axioms short_step
#print axioms deduction_nonneg
#print axioms short_regret_eq
#print axioms short_regret_le
end
end SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess
