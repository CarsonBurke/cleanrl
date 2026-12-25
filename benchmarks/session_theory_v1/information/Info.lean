import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

/-!
# Paying for information, against the Bayes-adaptive optimum

`Ω` holds everything unknown: the world and all noise. The prior is `p`. An action is a whole behaviour for one episode
(or for a block of episodes) and an observation is everything seen in it, so dynamics and delayed consequences inside an
episode are unrestricted. The posterior after history `h` is `p` restricted to the cell of `h`.
`χ : Ω → X` is the learning target.

* `info_rule_near_bayes_optimal`: maximise expected return + lam * (information about `χ`), one step ahead.
* `probe_then_commit_near_bayes_optimal`: follow one plan for `m` episodes, then play the most likely target behaviour.
-/

open Finset

namespace Info

variable {Ω A O X : Type*} [Fintype Ω] [Fintype X] [DecidableEq A] [DecidableEq O] [DecidableEq X]

abbrev Hist (A O : Type*) := List (A × O)

/-- What is seen and what is earned, given everything unknown, the past and the behaviour chosen. -/
structure Env (Ω A O : Type*) where
  obs : Ω → Hist A O → A → O
  ret : Ω → Hist A O → A → ℝ

variable (e : Env Ω A O)

/-- History, newest first. -/
def hist (π : Hist A O → A) (ω : Ω) : ℕ → Hist A O
  | 0 => []
  | t + 1 => (π (hist π ω t), e.obs ω (hist π ω t) (π (hist π ω t))) :: hist π ω t

/-- Return of episode `t`. -/
def pay (π : Hist A O → A) (ω : Ω) (t : ℕ) : ℝ := e.ret ω (hist e π ω t) (π (hist e π ω t))

/-- Bayes-expected return of the whole life. `V*_N` is its maximum over all `π`. -/
def value (p : Ω → ℝ) (π : Hist A O → A) (N : ℕ) : ℝ := ∑ ω, p ω * ∑ t ∈ range N, pay e π ω t

/-- Everything unknown that is still consistent with having seen `h` at time `t` under `π`. -/
def cell (π : Hist A O → A) (t : ℕ) (h : Hist A O) : Finset Ω := univ.filter fun ω => hist e π ω t = h

/-- Unnormalised posterior law of the target on a cell. -/
def law (p : Ω → ℝ) (χ : Ω → X) (E : Finset Ω) (x : X) : ℝ := ∑ ω ∈ E with χ ω = x, p ω

/-- Shannon negentropy of an unnormalised law `u`: minus mass times entropy of `u / mass`. -/
noncomputable def negEnt (u : X → ℝ) : ℝ := ∑ x, u x * Real.log (u x / ∑ y, u y)

/-- Expected increase of `U(posterior law of the target)` from doing `a` once. With `U = negEnt` this is the mutual
information between target and next observation, times the mass of the cell. -/
def gain (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (E : Finset Ω) (h : Hist A O) (a : A) : ℝ :=
  ∑ o ∈ E.image (fun ω => e.obs ω h a), U (law p χ (E.filter fun ω => e.obs ω h a = o)) - U (law p χ E)

/-- The uncertainty measures covered: convex and homogeneous, so more data never hurts on average. -/
structure Sublinear (U : (X → ℝ) → ℝ) : Prop where
  add_le : ∀ u v, (∀ x, 0 ≤ u x) → (∀ x, 0 ≤ v x) → U (u + v) ≤ U u + U v
  smul : ∀ (c : ℝ) u, 0 ≤ c → (∀ x, 0 ≤ u x) → U (fun x => c * u x) = c * U u

/-! ### Shannon information -/

omit [Fintype Ω] [Fintype X] in
theorem law_nonneg {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (χ : Ω → X) (E : Finset Ω) (x : X) : 0 ≤ law p χ E x :=
  sum_nonneg fun ω _ => hp ω

omit [Fintype Ω] in
theorem sum_law (p : Ω → ℝ) (χ : Ω → X) (E : Finset Ω) : ∑ x, law p χ E x = ∑ ω ∈ E, p ω :=
  sum_fiberwise E χ p

theorem log_sum_two {a b S T : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (haS : a ≤ S) (hbT : b ≤ T) :
    (a + b) * Real.log ((a + b) / (S + T)) ≤ a * Real.log (a / S) + b * Real.log (b / T) := by
  rcases ha.eq_or_lt with rfl | ha'
  · rcases hb.eq_or_lt with rfl | hb'
    · simp
    · have hT : 0 < T := hb'.trans_le hbT
      simp only [zero_add, zero_mul]
      exact mul_le_mul_of_nonneg_left
        (Real.log_le_log (by positivity) (div_le_div_of_nonneg_left hb hT (by linarith))) hb
  · have hS : 0 < S := ha'.trans_le haS
    rcases hb.eq_or_lt with rfl | hb'
    · simp only [add_zero, zero_mul]
      exact mul_le_mul_of_nonneg_left
        (Real.log_le_log (by positivity) (div_le_div_of_nonneg_left ha hS (by linarith))) ha
    · have hT : 0 < T := hb'.trans_le hbT
      have key : ∀ c R : ℝ, 0 < c → 0 < R →
          c * Real.log ((a + b) / (S + T)) - c * Real.log (c / R) ≤ (a + b) / (S + T) * R - c := by
        intro c R hc hR
        rw [← mul_sub, ← Real.log_div (by positivity) (by positivity)]
        calc c * Real.log ((a + b) / (S + T) / (c / R)) ≤ c * ((a + b) / (S + T) / (c / R) - 1) :=
              mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (by positivity)) hc.le
          _ = _ := by field_simp
      have h1 := key a S ha' hS
      have h2 := key b T hb' hT
      have h3 : (a + b) / (S + T) * S + (a + b) / (S + T) * T = a + b := by field_simp
      nlinarith

omit [DecidableEq X] in
theorem negEnt_sublinear : Sublinear (negEnt (X := X)) where
  add_le u v hu hv := by
    unfold negEnt
    rw [← sum_add_distrib]
    refine sum_le_sum fun x _ => ?_
    simp only [Pi.add_apply, sum_add_distrib]
    exact log_sum_two (hu x) (hv x) (single_le_sum (fun y _ => hu y) (mem_univ x))
      (single_le_sum (fun y _ => hv y) (mem_univ x))
  smul c u hc _ := by
    unfold negEnt
    rw [mul_sum]
    refine sum_congr rfl fun x _ => ?_
    rcases hc.eq_or_lt with rfl | hc
    · simp
    · rw [← mul_sum, mul_div_mul_left _ _ hc.ne', mul_assoc]

omit [DecidableEq X] in
theorem negEnt_nonpos (u : X → ℝ) (hu : ∀ x, 0 ≤ u x) : negEnt u ≤ 0 :=
  sum_nonpos fun x _ => mul_nonpos_of_nonneg_of_nonpos (hu x) <|
    Real.log_nonpos (div_nonneg (hu x) (sum_nonneg fun y _ => hu y)) <|
      div_le_one_of_le₀ (single_le_sum (fun y _ => hu y) (mem_univ x)) (sum_nonneg fun y _ => hu y)

omit [DecidableEq X] in
/-- Entropy of a probability law is at most `log |X|`. -/
theorem neg_negEnt_le_log_card (u : X → ℝ) (hu : ∀ x, 0 ≤ u x) (h1 : ∑ x, u x = 1) :
    -negEnt u ≤ Real.log (Fintype.card X) := by
  have hX : (0 : ℝ) < Fintype.card X := by
    rcases isEmpty_or_nonempty X with h | h
    · simp at h1
    · exact_mod_cast Fintype.card_pos
  have key : ∀ x, -(u x * Real.log (u x)) - u x * Real.log (Fintype.card X) ≤ 1 / Fintype.card X - u x := by
    intro x
    rcases (hu x).eq_or_lt with h | h
    · rw [← h]; simp
    · have h2 := Real.log_le_sub_one_of_pos (show 0 < 1 / (Fintype.card X * u x) by positivity)
      rw [Real.log_div one_ne_zero (by positivity), Real.log_mul hX.ne' h.ne', Real.log_one] at h2
      have h3 := mul_le_mul_of_nonneg_left h2 h.le
      have h4 : u x * (1 / (Fintype.card X * u x) - 1) = 1 / Fintype.card X - u x := by field_simp
      linarith [h3, h4]
  have := sum_le_sum fun x (_ : x ∈ (univ : Finset X)) => key x
  simp only [sum_sub_distrib, sum_neg_distrib, ← sum_mul, h1, sum_const, card_univ, nsmul_eq_mul] at this
  rw [mul_one_div_cancel hX.ne'] at this
  simp only [negEnt, h1, div_one]
  linarith

/-! ### Data processing -/

omit [Fintype X] [DecidableEq X] in
theorem Sublinear.zero {U : (X → ℝ) → ℝ} (hU : Sublinear U) : U 0 = 0 := by
  have := hU.smul 0 0 le_rfl fun _ => le_rfl
  simp only [zero_mul] at this
  exact this

omit [Fintype X] [DecidableEq X] in
theorem Sublinear.sum_le {U : (X → ℝ) → ℝ} (hU : Sublinear U) {ι : Type*} (s : Finset ι) (u : ι → X → ℝ)
    (hu : ∀ i x, 0 ≤ u i x) : U (∑ i ∈ s, u i) ≤ ∑ i ∈ s, U (u i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [hU.zero]
  | insert i s hi ih =>
    rw [sum_insert hi, sum_insert hi]
    exact (hU.add_le _ _ (hu i) fun x => by rw [Finset.sum_apply]; exact sum_nonneg fun j _ => hu j x).trans (by linarith)

omit [Fintype Ω] [Fintype X] in
theorem law_split (p : Ω → ℝ) (χ : Ω → X) (E : Finset Ω) (f : Ω → O) :
    law p χ E = ∑ o ∈ E.image f, law p χ (E.filter fun ω => f ω = o) := by
  classical
  ext x
  rw [Finset.sum_apply]
  unfold law
  rw [← sum_fiberwise_of_maps_to (s := E.filter fun ω => χ ω = x) (t := E.image f) (g := f)
    fun ω hω => mem_image_of_mem f (mem_filter.mp hω).1]
  exact sum_congr rfl fun o _ => by rw [filter_filter, filter_filter]; simp only [and_comm]

omit [Fintype Ω] [Fintype X] [DecidableEq A] in
theorem gain_nonneg {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (χ : Ω → X) {U : (X → ℝ) → ℝ} (hU : Sublinear U)
    (E : Finset Ω) (h : Hist A O) (a : A) : 0 ≤ gain e p χ U E h a := by
  have := hU.sum_le (E.image fun ω => e.obs ω h a) (fun o => law p χ (E.filter fun ω => e.obs ω h a = o))
    fun o x => law_nonneg hp _ _ _
  rw [← law_split p χ E fun ω => e.obs ω h a] at this
  unfold gain; linarith

/-! ### The information rule -/

/-- Certainty about the target after `t` episodes, averaged over histories. With `negEnt`: minus conditional entropy. -/
def certainty (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (π : Hist A O → A) (t : ℕ) : ℝ :=
  ∑ h ∈ univ.image fun ω => hist e π ω t, U (law p χ (cell e π t h))

/-- Posterior score of one behaviour at `h`: return plus price times information about the target. -/
def score (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (lam : ℝ) (E : Finset Ω) (h : Hist A O) (a : A) : ℝ :=
  ∑ ω ∈ E, p ω * e.ret ω h a + lam * gain e p χ U E h a

/-- The explicit rule: on its own histories it picks a highest score. -/
def IsInfoRule (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (lam : ℝ) (π : Hist A O → A) : Prop :=
  ∀ ω t a, score e p χ U lam (cell e π t (hist e π ω t)) (hist e π ω t) a ≤
    score e p χ U lam (cell e π t (hist e π ω t)) (hist e π ω t) (π (hist e π ω t))

/-- `ω` would have produced the observations in `h`. Does not mention a policy. -/
def Consistent (ω : Ω) : Hist A O → Prop
  | [] => True
  | (a, o) :: h => e.obs ω h a = o ∧ Consistent ω h

open Classical in
/-- The rule itself: at `h`, a highest score under the posterior given `h`. -/
noncomputable def infoRule [Finite A] [Nonempty A] (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (lam : ℝ)
    (h : Hist A O) : A := (Finite.exists_max (score e p χ U lam (univ.filter fun ω => Consistent e ω h) h)).choose

omit [Fintype Ω] [DecidableEq A] [DecidableEq O] in
theorem consistent_iff (π : Hist A O → A) (ω ω' : Ω) : ∀ t, Consistent e ω' (hist e π ω t) ↔ hist e π ω' t = hist e π ω t
  | 0 => by simp [Consistent, hist]
  | t + 1 => by
    simp only [Consistent, hist, consistent_iff π ω ω' t, List.cons.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨h1, h2⟩; rw [h2]; exact ⟨⟨rfl, h1⟩, rfl⟩
    · rintro ⟨⟨_, h1⟩, h2⟩; rw [h2] at h1; exact ⟨h1, h2⟩

omit [Fintype X] in
theorem infoRule_isInfoRule [Finite A] [Nonempty A] (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (lam : ℝ) :
    IsInfoRule e p χ U lam (infoRule e p χ U lam) := by
  classical
  intro ω t a
  have hc : cell e (infoRule e p χ U lam) t (hist e (infoRule e p χ U lam) ω t) =
      univ.filter fun ω' => Consistent e ω' (hist e (infoRule e p χ U lam) ω t) := by
    ext ω'; simp [cell, consistent_iff]
  rw [hc]
  exact (Finite.exists_max (score e p χ U lam (univ.filter fun ω' => Consistent e ω' _) _)).choose_spec a

omit [Fintype X] in
theorem certainty_succ (p : Ω → ℝ) (χ : Ω → X) (U : (X → ℝ) → ℝ) (π : Hist A O → A) (t : ℕ) :
    certainty e p χ U π (t + 1) - certainty e p χ U π t =
      ∑ h ∈ univ.image fun ω => hist e π ω t, gain e p χ U (cell e π t h) h (π h) := by
  classical
  unfold certainty gain
  rw [sum_sub_distrib]
  congr 1
  rw [← sum_fiberwise_of_maps_to (s := univ.image fun ω => hist e π ω (t + 1)) (t := univ.image fun ω => hist e π ω t)
    (g := List.tail) (by
      intro h hh
      obtain ⟨ω, -, rfl⟩ := mem_image.mp hh
      exact mem_image.mpr ⟨ω, mem_univ _, rfl⟩)]
  refine sum_congr rfl fun h _ => ?_
  symm
  refine sum_bij (fun o _ => (π h, o) :: h) ?_ ?_ ?_ ?_
  · intro o ho
    obtain ⟨ω, hω, rfl⟩ := mem_image.mp ho
    have hh : hist e π ω t = h := (mem_filter.mp hω).2
    exact mem_filter.mpr ⟨mem_image.mpr ⟨ω, mem_univ _, by simp only [hist, hh]⟩, rfl⟩
  · intro o _ o' _ heq
    simpa using heq
  · intro h' hh'
    obtain ⟨h1, h2⟩ := mem_filter.mp hh'
    obtain ⟨ω, -, rfl⟩ := mem_image.mp h1
    have hh : hist e π ω t = h := h2
    exact ⟨e.obs ω h (π h), mem_image.mpr ⟨ω, mem_filter.mpr ⟨mem_univ _, hh⟩, rfl⟩, by simp only [hist, hh]⟩
  · intro o _
    congr 2
    ext ω
    simp only [cell, mem_filter, mem_univ, true_and, hist, List.cons.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨h1, h2⟩; subst h1; exact ⟨⟨rfl, h2⟩, rfl⟩
    · rintro ⟨⟨_, h2⟩, h3⟩; subst h3; exact ⟨rfl, h2⟩

theorem sum_cells (π : Hist A O → A) (t : ℕ) (f : Ω → ℝ) :
    ∑ h ∈ univ.image fun ω => hist e π ω t, ∑ ω ∈ cell e π t h, f ω = ∑ ω, f ω :=
  sum_fiberwise_of_maps_to (s := univ) (g := fun ω => hist e π ω t) (fun ω _ => mem_image_of_mem _ (mem_univ ω)) f

omit [DecidableEq A] [DecidableEq O] in
theorem value_le {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) {top : Ω → ℝ} (htop : ∀ ω h a, e.ret ω h a ≤ top ω)
    (σ : Hist A O → A) (N : ℕ) : value e p σ N ≤ N * ∑ ω, p ω * top ω := by
  unfold value
  rw [mul_sum]
  refine sum_le_sum fun ω _ => ?_
  calc p ω * ∑ t ∈ range N, pay e σ ω t ≤ p ω * ∑ _t ∈ range N, top ω :=
        mul_le_mul_of_nonneg_left (sum_le_sum fun t _ => htop ω _ _) (hp ω)
    _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]; ring

/-- `top` is any bar that `σ` does not beat on average; by `value_le` the best return in each world is one.
If at each history the rule meets, SOME behaviour loses at most `lam` times the information it gives about the target,
plus `ε`, then the rule loses at most `lam * H(χ) + ε N` in total against every policy, so against `V*_N`. -/
theorem info_rule_near_bayes_optimal {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) (χ : Ω → X)
    (top : Ω → ℝ) {lam ε : ℝ} (hlam : 0 ≤ lam)
    (π : Hist A O → A) (hπ : IsInfoRule e p χ negEnt lam π)
    (hpay : ∀ ω t, ∃ a, ∑ ω' ∈ cell e π t (hist e π ω t), p ω' * (top ω' - e.ret ω' (hist e π ω t) a) ≤
      lam * gain e p χ negEnt (cell e π t (hist e π ω t)) (hist e π ω t) a
        + ε * ∑ ω' ∈ cell e π t (hist e π ω t), p ω')
    (σ : Hist A O → A) (N : ℕ) (hσ : value e p σ N ≤ N * ∑ ω, p ω * top ω) :
    value e p σ N - value e p π N ≤ lam * Real.log (Fintype.card X) + ε * N := by
  have step : ∀ t, ∑ ω, p ω * (top ω - pay e π ω t) ≤
      lam * (certainty e p χ negEnt π (t + 1) - certainty e p χ negEnt π t) + ε := by
    intro t
    rw [certainty_succ, mul_sum, ← sum_cells e π t]
    calc _ ≤ ∑ h ∈ univ.image fun ω => hist e π ω t,
          (lam * gain e p χ negEnt (cell e π t h) h (π h) + ε * ∑ ω ∈ cell e π t h, p ω) := by
          refine sum_le_sum fun h hh => ?_
          obtain ⟨ω, -, rfl⟩ := mem_image.mp hh
          obtain ⟨a, ha⟩ := hpay ω t
          have hs := hπ ω t a
          unfold score at hs
          have hc : ∑ ω' ∈ cell e π t (hist e π ω t), p ω' * (top ω' - pay e π ω' t) =
              ∑ ω' ∈ cell e π t (hist e π ω t), p ω' * (top ω' - e.ret ω' (hist e π ω t) (π (hist e π ω t))) :=
            sum_congr rfl fun ω' hω' => by unfold pay; rw [(mem_filter.mp hω').2]
          rw [hc]
          simp only [mul_sub, sum_sub_distrib] at ha ⊢
          linarith
      _ = _ := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, sum_cells, hp1, mul_one]
  have tel := sum_le_sum fun t (_ : t ∈ range N) => step t
  rw [sum_add_distrib, ← mul_sum, sum_range_sub, sum_const, card_range, nsmul_eq_mul] at tel
  have hN : certainty e p χ negEnt π N ≤ 0 := sum_nonpos fun h _ => negEnt_nonpos _ (law_nonneg hp χ _)
  have h0 : -certainty e p χ negEnt π 0 ≤ Real.log (Fintype.card X) := by
    have : Nonempty Ω := by
      by_contra hne
      rw [not_nonempty_iff] at hne
      simp at hp1
    have hc : certainty e p χ negEnt π 0 = negEnt (law p χ univ) := by
      simp [certainty, hist, cell, image_const, univ_nonempty]
    rw [hc]
    exact neg_negEnt_le_log_card _ (law_nonneg hp χ _) (by rw [sum_law, hp1])
  have hval : ∑ t ∈ range N, ∑ ω, p ω * (top ω - pay e π ω t) = N * ∑ ω, p ω * top ω - value e p π N := by
    rw [sum_comm]
    unfold value
    rw [mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun ω _ => ?_
    rw [← mul_sum, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul]; ring
  rw [hval] at tel
  nlinarith [mul_le_mul_of_nonneg_left (show certainty e p χ negEnt π N - certainty e p χ negEnt π 0 ≤
    Real.log (Fintype.card X) by linarith) hlam]

/-! ### One plan, then commit -/

variable [Nonempty X]

/-- Most likely target on a cell. -/
noncomputable def mode (p : Ω → ℝ) (χ : Ω → X) (E : Finset Ω) : X := (Finite.exists_max (law p χ E)).choose

omit [Fintype Ω] [DecidableEq A] [DecidableEq O] in
theorem le_mode (p : Ω → ℝ) (χ : Ω → X) (E : Finset Ω) (x : X) : law p χ E x ≤ law p χ E (mode p χ E) :=
  (Finite.exists_max (law p χ E)).choose_spec x

omit [Fintype Ω] in
/-- Error mass of the most likely target is at most mass times entropy (nats). -/
theorem mode_error_le {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (χ : Ω → X) (E : Finset Ω) :
    ∑ ω ∈ E, p ω * (if χ ω = mode p χ E then 0 else 1) ≤ -negEnt (law p χ E) := by
  set u := law p χ E
  set M := u (mode p χ E)
  set S := ∑ y, u y with hS
  have hu : ∀ x, 0 ≤ u x := law_nonneg hp χ E
  have hMS : M ≤ S := single_le_sum (fun y _ => hu y) (mem_univ _)
  have hl : ∑ ω ∈ E, p ω * (if χ ω = mode p χ E then 0 else 1) = S - M := by
    have h1 : S = ∑ ω ∈ E, p ω := sum_law p χ E
    have h2 : M = ∑ ω ∈ E, if χ ω = mode p χ E then p ω else 0 := by rw [← sum_filter]; rfl
    rw [h1, h2, ← sum_sub_distrib]
    exact sum_congr rfl fun ω _ => by split_ifs <;> simp
  rw [hl]
  have hM : 0 ≤ M := hu _
  rcases (hM.trans hMS).eq_or_lt with h0 | hpos
  · linarith [negEnt_nonpos u hu]
  · unfold negEnt
    rw [← sum_neg_distrib]
    have hterm : ∀ x, u x * (1 - M / S) ≤ -(u x * Real.log (u x / S)) := by
      intro x
      rcases (hu x).eq_or_lt with h | h
      · rw [← h]; simp
      · have h1 := Real.log_le_sub_one_of_pos (show 0 < u x / S by positivity)
        have h2 : u x / S ≤ M / S := div_le_div_of_nonneg_right (le_mode p χ E x) hpos.le
        nlinarith
    calc S - M = ∑ x, u x * (1 - M / S) := by rw [← sum_mul, ← hS]; field_simp
      _ ≤ _ := sum_le_sum fun x _ => hterm x

/-- Follow `q` for `m` episodes, then play the behaviour `act` of the target most likely given those episodes. -/
noncomputable def commit (p : Ω → ℝ) (χ : Ω → X) (act : X → A) (q : Hist A O → A) (m : ℕ) (h : Hist A O) : A :=
  if h.length < m then q h else act (mode p χ (cell e q m (h.drop (h.length - m))))

omit [Fintype Ω] [DecidableEq A] [DecidableEq O] in
theorem hist_length (π : Hist A O → A) (ω : Ω) : ∀ t, (hist e π ω t).length = t
  | 0 => rfl
  | t + 1 => by simp [hist, hist_length π ω t]

theorem commit_hist_early (p : Ω → ℝ) (χ : Ω → X) (act : X → A) (q : Hist A O → A) (m : ℕ) (ω : Ω) :
    ∀ t ≤ m, hist e (commit e p χ act q m) ω t = hist e q ω t
  | 0, _ => rfl
  | t + 1, ht => by
    have ih := commit_hist_early p χ act q m ω t (by omega)
    have : commit e p χ act q m (hist e q ω t) = q (hist e q ω t) := by
      rw [commit, ite_eq_left (by rw [hist_length]; omega)]
    simp only [hist, ih, this]

theorem commit_hist_late (p : Ω → ℝ) (χ : Ω → X) (act : X → A) (q : Hist A O → A) (m : ℕ) (ω : Ω) :
    ∀ s, (hist e (commit e p χ act q m) ω (m + s)).drop s = hist e q ω m
  | 0 => by simpa using commit_hist_early e p χ act q m ω m le_rfl
  | s + 1 => by simpa [hist, ← add_assoc] using commit_hist_late p χ act q m ω s

/-- Posterior entropy (nats) of the target left after following `q` for `m` episodes. -/
noncomputable def residual (p : Ω → ℝ) (χ : Ω → X) (q : Hist A O → A) (m : ℕ) : ℝ := -certainty e p χ negEnt q m

omit [Nonempty X] in
/-- If the learning episodes determine the target, nothing is left. -/
theorem residual_eq_zero (p : Ω → ℝ) (χ : Ω → X) (q : Hist A O → A) (m : ℕ)
    (hdet : ∀ ω ω', hist e q ω m = hist e q ω' m → χ ω = χ ω') : residual e p χ q m = 0 := by
  rw [residual, certainty, neg_eq_zero]
  refine sum_eq_zero fun h hh => ?_
  obtain ⟨ω, -, rfl⟩ := mem_image.mp hh
  have hχ : ∀ ω' ∈ cell e q m (hist e q ω m), χ ω' = χ ω := fun ω' h' => hdet _ _ (mem_filter.mp h').2
  unfold negEnt
  rw [sum_law]
  refine sum_eq_zero fun x _ => ?_
  by_cases hx : χ ω = x
  · have : law p χ (cell e q m (hist e q ω m)) x = ∑ ω' ∈ cell e q m (hist e q ω m), p ω' := by
      rw [law, filter_true_of_mem fun ω' h' => (hχ ω' h').trans hx]
    rw [this]
    by_cases h0 : ∑ ω' ∈ cell e q m (hist e q ω m), p ω' = 0
    · simp [h0]
    · rw [div_self h0, Real.log_one, mul_zero]
  · rw [law, filter_false_of_mem fun ω' h' hx' => hx ((hχ ω' h').symm.trans hx')]
    simp

/-- `b` is any per-episode bar that `σ` does not beat. The loss is at most: what the `m` learning episodes fall short of the
bar, once, plus for each later episode `ε` (average shortfall of the target behaviour) and `Δ` times the entropy the
learning episodes leave. -/
theorem probe_then_commit_near_bayes_optimal {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (χ : Ω → X)
    (act : X → A) (q : Hist A O → A) (m n : ℕ) {b ε Δ : ℝ} (hΔ : 0 ≤ Δ)
    (hrange : ∀ ω h x, e.ret ω h (act (χ ω)) - e.ret ω h (act x) ≤ Δ)
    (htarget : ∀ s < n, b - ∑ ω, p ω * e.ret ω (hist e (commit e p χ act q m) ω (m + s)) (act (χ ω)) ≤ ε)
    (σ : Hist A O → A) (hσ : value e p σ (m + n) ≤ (m + n : ℕ) * b) :
    value e p σ (m + n) - value e p (commit e p χ act q m) (m + n) ≤
      (m * b - value e p q m) + n * (ε + Δ * residual e p χ q m) := by
  set κ := commit e p χ act q m with hκ
  have herr : ∑ ω, p ω * (if χ ω = mode p χ (cell e q m (hist e q ω m)) then 0 else 1) ≤ residual e p χ q m := by
    rw [residual, certainty, ← sum_neg_distrib, ← sum_cells e q m]
    refine sum_le_sum fun h _ => le_trans (le_of_eq ?_) (mode_error_le hp χ (cell e q m h))
    exact sum_congr rfl fun ω hω => by rw [(mem_filter.mp hω).2]
  have late : ∀ s < n, b - ∑ ω, p ω * pay e κ ω (m + s) ≤ ε + Δ * residual e p χ q m := by
    intro s hs
    have hpay : ∀ ω, pay e κ ω (m + s) =
        e.ret ω (hist e κ ω (m + s)) (act (mode p χ (cell e q m (hist e q ω m)))) := by
      intro ω
      have : κ (hist e κ ω (m + s)) = act (mode p χ (cell e q m (hist e q ω m))) := by
        have hd := commit_hist_late e p χ act q m ω s
        rw [← hκ] at hd
        conv_lhs => rw [hκ]
        rw [commit, ite_eq_right (by rw [hist_length]; omega), hist_length, Nat.add_sub_cancel_left, hd]
      rw [pay, this]
    have h1 : ∑ ω, p ω * e.ret ω (hist e κ ω (m + s)) (act (χ ω)) - ∑ ω, p ω * pay e κ ω (m + s) ≤
        Δ * ∑ ω, p ω * (if χ ω = mode p χ (cell e q m (hist e q ω m)) then 0 else 1) := by
      rw [← sum_sub_distrib, mul_sum]
      refine sum_le_sum fun ω _ => ?_
      rw [hpay, ← mul_sub]
      split_ifs with hx
      · rw [← hx]; simp
      · nlinarith [hrange ω (hist e κ ω (m + s)) (mode p χ (cell e q m (hist e q ω m))), hp ω]
    linarith [htarget s hs, mul_le_mul_of_nonneg_left herr hΔ]
  have hval : value e p κ (m + n) = value e p q m + ∑ s ∈ range n, ∑ ω, p ω * pay e κ ω (m + s) := by
    unfold value
    rw [sum_comm, ← sum_add_distrib]
    refine sum_congr rfl fun ω _ => ?_
    rw [sum_range_add, mul_add, mul_sum (range n)]
    congr 2
    refine sum_congr rfl fun t ht => ?_
    have ht' := mem_range.mp ht
    have h1 := commit_hist_early e p χ act q m ω t ht'.le
    have h2 := commit_hist_early e p χ act q m ω (t + 1) ht'
    simp only [hist, List.cons.injEq, Prod.mk.injEq] at h2
    rw [pay, pay, hκ, h2.1.1, h1]
  have tail := sum_le_sum fun s (hs : s ∈ range n) => late s (mem_range.mp hs)
  rw [sum_sub_distrib, sum_const, sum_const, card_range, nsmul_eq_mul, nsmul_eq_mul] at tail
  push_cast at hσ
  rw [hval]
  linarith

end Info
#print axioms Info.gain_nonneg
#print axioms Info.negEnt_sublinear
#print axioms Info.value_le
#print axioms Info.infoRule_isInfoRule
#print axioms Info.info_rule_near_bayes_optimal
#print axioms Info.probe_then_commit_near_bayes_optimal
