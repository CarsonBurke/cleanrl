import GeneralizingClaims
import BarrierRevisions

/-!
# What a delay costs

A fresh repair cannot hide delay in a one-observation problem if each claim is
convex in length and anchored at one. With fixed claims even a uniformly small
error can be paid at every step. We separate the actual loss from the movement
bound, which can be larger.
-/

open Finset SelfBootstrapRegret SelfBootstrapRegret.EpisodicBayesModel

namespace SelfBootstrapRegret.EpisodicBayesModel

/-- The current decision must either move the continuation claim or exhibit a
pre-write discrepancy. This scalar inequality holds for any scores, including
scores at the written weights. The claim may be changed at the next decision. -/
theorem convex_clock_charge {f : ℕ → ℝ} (hc : DiscreteConvex f) (hz : f 1 = 0)
    {k : ℕ} (hk : 1 < k) {chosen other : ℝ} (h : other ≤ chosen) :
    other ≤ ((k : ℝ) - 1) * (f (k+1) - chosen) + k * (chosen - f k) := by
  have hr := convex_length_forces_rise hc hk (Nat.le_succ k)
  have hpos : (0 : ℝ) < k - 1 := by exact sub_pos.mpr (by exact_mod_cast hk)
  rw [hz, sub_zero, Nat.cast_succ, Nat.cast_one, add_sub_cancel_left, one_div, ← div_eq_inv_mul]
    at hr
  have hp := (div_le_iff₀ hpos).mp (le_sub_iff_add_le'.mpr hr)
  linarith

/-- If the chosen score is the claim one step shorter, there is no progress to
offset the discrepancy. In particular this holds for myopic pay without news. -/
theorem convex_wait_charge {f : ℕ → ℝ} (hc : DiscreteConvex f) (hz : f 1 = 0)
    {k : ℕ} (hk : 1 < k) {other : ℝ} (h : other ≤ f k) :
    other ≤ ((k : ℝ) - 1) * (f (k+1) - f k) := by
  simpa using convex_clock_charge hc hz hk h

end SelfBootstrapRegret.EpisodicBayesModel

namespace BarrierRevisions

noncomputable section

local notation "b₀" => fairPrior

/-- Revealing the sign would pay the known immediate price and then remove doubt.
Nonnegative claims at told beliefs suffice. -/
lemma reveal_floor (F : ℕ → Belief Bool → ℝ) (k : ℕ)
    (hf : ∀ i, 0 ≤ F k (pointBelief i)) :
    -1 + (k : ℝ)/2 ≤ barrierModel.Qhat F k b₀ true := by
  have hy : barrierModel.expLearnYield b₀ true = 1/2 := activation_horizon_barrier.2.2
  rw [Qhat, adv, reveal_mean, fair_rate, hy, reveal_after]
  norm_num [fairPrior]
  linarith [hf true, hf false]

theorem wait_costs_quarter (F : ℕ → Belief Bool → ℝ) (k : ℕ) (hk : 3 ≤ k)
    (hc : DiscreteConvex (fun j => F j b₀)) (hz : F 1 b₀ = 0)
    (hf : ∀ i, 0 ≤ F k (pointBelief i))
    (hw : barrierModel.Qhat F k b₀ false = barrierModel.T_boot F k b₀) :
    1/4 ≤ F (k+1) b₀ - barrierModel.T_boot F k b₀ := by
  rw [safe_score] at hw
  have ho := (reveal_floor F k hf).trans (barrierModel.Qhat_le_T_boot F k b₀ true)
  rw [← hw] at ho ⊢
  have h := convex_wait_charge hc hz (by omega : 1 < k) ho
  have hn : (3 : ℝ) ≤ k := by exact_mod_cast hk
  exact le_of_mul_le_mul_left (by linarith) (by linarith : 0 < (k : ℝ)-1)

/-- The current-clock repair that hides the entire discrepancy does violate
convexity. Its most recent slope in length is zero after a strictly positive one. -/
theorem repaired_not_convex (j : ℕ) :
    ¬ DiscreteConvex (fun i => repaired (j+3) i b₀) := by
  intro hc
  have step := hc (j+1)
  simp [repaired, free, fair_gain] at step
  linarith

/-! ## Repeated charges on the fair course -/

lemma at_point (k : ℕ) (i : Bool) : barrierModel.G k (pointBelief i) = 0 := by
  have h := (move_bounded k (pointBelief i)).1
  rw [free, no_value_told, mul_zero] at h
  exact le_antisymm (by linarith) (barrierModel.learningValue_nonneg _ _)

lemma active (j : ℕ) : barrierModel.G (j+3) b₀ = j / (2 : ℝ) := by
  cases j with
  | zero => rw [activation_horizon_barrier.1 _ (by decide)]; norm_num
  | succ n =>
      rw [(activation_horizon_barrier.2.1 _ (by omega)).1]
      push_cast
      ring

lemma leading_try (j : ℕ) : pick barrierModel.G (j+3) b₀ = true := by
  rw [pick, safe_score, reveal_score _ _ (at_point _), active]
  apply decide_eq_true
  push_cast
  linarith

lemma no_try (k : ℕ) (hk : k ≤ 2) : pick barrierModel.G k b₀ = false := by
  rw [pick, safe_score, reveal_score _ _ (at_point _), activation_horizon_barrier.1 _ (by omega)]
  apply decide_eq_false
  have hn : (k : ℝ) ≤ 2 := by exact_mod_cast hk
  linarith

lemma at_prior_bounded (k : ℕ) : free k b₀ - barrierModel.G k b₀ ≤ 1 := by
  by_cases h : k ≤ 2
  · rw [activation_horizon_barrier.1 _ (by omega), free, fair_gain]
    interval_cases k <;> norm_num
  · obtain ⟨n, rfl⟩ : ∃ n, k = n+3 := ⟨k-3, by omega⟩
    rw [active, free, fair_gain]
    simp
    linarith

lemma step_at_wait (f : ℕ → Belief Bool → ℝ) (k : ℕ) :
    barrierModel.polSum (pick free) f (fun _ => 0) (k+1) b₀ =
    f k b₀ + barrierModel.polSum (pick free) f (fun _ => 0) k b₀ := by
  rw [polSum, free_wait, safe_after]

lemma waiting_earns_zero (k : ℕ) : barrierModel.V_pol (pick free) k b₀ = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => rw [V_pol, free_wait, safe_mean, safe_after, ih, zero_add]

private lemma first_three_zero (f : ℕ → Belief Bool → ℝ) (hf : ∀ i ≤ 2, f i b₀ = 0) :
    barrierModel.polSum (pick free) f (fun _ => 0) 3 b₀ = 0 := by
  rw [step_at_wait, step_at_wait, step_at_wait, hf 2 (by decide), hf 1 (by decide),
      hf 0 (by decide), polSum]
  norm_num

lemma charge_active (j : ℕ) :
    barrierModel.moveGap barrierModel.G free (pick barrierModel.G) (pick free) (j+3) b₀ = 1 := by
  rw [moveGap, leading_try, free_wait, moved, moved, safe_after, reveal_after]
  simp [free, fair_gain, active, no_value_told, at_point]
  ring

/-- Despite a bound of one on the reachable errors and three on all beliefs, every
active decision costs one in the movement bound and half in actual regret. -/
theorem fixed_loss (n : ℕ) :
    barrierModel.polSum (pick free)
      (barrierModel.moveGap barrierModel.G free (pick barrierModel.G) (pick free))
      (fun _ => 0) (n+3) b₀ = n ∧
    barrierModel.W (n+3) b₀ - barrierModel.V_pol (pick free) (n+3) b₀ = n / (2 : ℝ) := by
  constructor
  · induction n with
    | zero =>
        rw [Nat.cast_zero]
        exact first_three_zero _ fun i hi => by rw [moveGap, free_wait, no_try _ hi, sub_self]
    | succ n ih =>
        rw [show n.succ + 3 = n+3+1 by omega, step_at_wait, charge_active, ih, Nat.cast_succ]
        ring
  · rw [waiting_earns_zero, sub_zero, ← active]
    simp [G, fair_rate]

/-- The zero claim leads to the same first decisions as the true claim on this
course. It assigns a much larger margin to them. -/
lemma zero_pick (k : ℕ) :
    pick (fun _ _ => 0) k b₀ = pick barrierModel.G k b₀ := by
  by_cases hk : k ≤ 2
  · rw [no_try _ hk, pick, safe_score, reveal_score _ _ (by simp)]
    apply decide_eq_false
    have hn : (k : ℝ) ≤ 2 := by exact_mod_cast hk
    linarith
  · obtain ⟨j, rfl⟩ : ∃ j, k = j+3 := ⟨k-3, by omega⟩
    rw [leading_try, pick, safe_score, reveal_score _ _ (by simp)]
    apply decide_eq_true
    push_cast
    linarith [Nat.cast_nonneg (α := ℝ) j]

/-- For a wrong old claim even the old-coordinate forgone term in the exact
decomposition can be quadratic. The executed policies and physical pay have not
changed on the relevant course. -/
theorem zero_forgone (n : ℕ) :
    barrierModel.forgone (fun _ _ => 0) (pick free) (n+3) b₀ =
      (n : ℝ) * (n+1) / 4 := by
  unfold forgone
  induction n with
  | zero =>
      norm_num
      refine first_three_zero _ fun i hi => ?_
      rw [← pick_greedy _ i b₀, zero_pick, no_try _ hi, free_wait, sub_self]
  | succ n ih =>
      rw [show n.succ + 3 = n+3+1 by omega, step_at_wait, ih, ← pick_greedy _ (n+3) b₀,
        zero_pick, leading_try, free_wait, safe_score, reveal_score _ _ (by simp)]
      push_cast
      ring

theorem zero_movement (n : ℕ) :
    barrierModel.polSum (pick free)
      (barrierModel.moveGap (fun _ _ => 0) free (pick (fun _ _ => 0)) (pick free))
      (fun _ => 0) (n+3) b₀ = (n : ℝ) * (n+3) / 4 := by
  induction n with
  | zero =>
      norm_num
      refine first_three_zero _ fun i hi => ?_
      rw [moveGap, zero_pick, no_try _ hi, free_wait, sub_self]
  | succ n ih =>
      rw [show n.succ + 3 = n+3+1 by omega, step_at_wait, ih, moveGap, zero_pick,
        leading_try, free_wait, moved, moved, safe_after, reveal_after]
      simp [free, fair_gain, no_value_told]
      ring

#print axioms convex_clock_charge
#print axioms convex_wait_charge
#print axioms wait_costs_quarter
#print axioms repaired_not_convex
#print axioms at_prior_bounded
#print axioms fixed_loss
#print axioms zero_forgone
#print axioms zero_movement
end
end BarrierRevisions
