import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic

/-!
# Uncertainty about Q is not enough

`K` equally likely worlds. Arm `some j` pays 1 in world `j` and 0 elsewhere. The probe `none` always pays 0.
If `informative`, the probe shows which world this is; otherwise it shows nothing. Rewards, hence `Q*` in every world
and any posterior over `Q*`, are the same functions in both versions.

A rule that only plays actions optimal in SOME world (optimism and posterior sampling, over values or over models)
never probes, because the probe is optimal in none. It loses `(K-1)/2` on average; probing once loses 1.
-/

open Finset

namespace Probe

variable {K : ℕ}

abbrev Act (K : ℕ) := Option (Fin K)
abbrev Obs (K : ℕ) := Option (Fin K) × Bool
abbrev Hist (K : ℕ) := List (Act K × Obs K)

def rew (w : Fin K) (a : Act K) : ℝ := if a = some w then 1 else 0

/-- What is seen: the probe's reading, and whether the reward was 1. -/
def obs (informative : Bool) (w : Fin K) (a : Act K) : Obs K :=
  (if a = none ∧ informative then some w else none, decide (a = some w))

/-- History, newest first, when `π` acts in world `w`. -/
def hist (i : Bool) (π : Hist K → Act K) (w : Fin K) : ℕ → Hist K
  | 0 => []
  | t + 1 => (π (hist i π w t), obs i w (π (hist i π w t))) :: hist i π w t

/-- Loss over `N` episodes against knowing the world (the best arm pays 1). -/
def loss (i : Bool) (π : Hist K → Act K) (w : Fin K) (N : ℕ) : ℝ := ∑ t ∈ range N, (1 - rew w (π (hist i π w t)))

/-- `a` is optimal in at least one world. -/
def PlausiblyOptimal (a : Act K) : Prop := ∃ w, ∀ a', rew w a' ≤ rew w a

theorem probe_never_plausibly_optimal : ¬ PlausiblyOptimal (none : Act K) := by
  rintro ⟨w, h⟩
  have := h (some w)
  norm_num [rew] at this

/-- The all-miss history of `π`: what it sees while every arm it tries is wrong. -/
def blind (π : Hist K → Act K) : ℕ → Hist K
  | 0 => []
  | t + 1 => (π (blind π t), (none, false)) :: blind π t

theorem hist_eq_blind (i : Bool) (π : Hist K → Act K) (hπ : ∀ h, PlausiblyOptimal (π h)) (w : Fin K) :
    ∀ t, (∀ s < t, π (blind π s) ≠ some w) → hist i π w t = blind π t
  | 0, _ => rfl
  | t + 1, h => by
    have ih := hist_eq_blind i π hπ w t fun s hs => h s (hs.trans t.lt_succ_self)
    have h1 : π (blind π t) ≠ some w := h t t.lt_succ_self
    have h2 : π (blind π t) ≠ none := fun e => probe_never_plausibly_optimal (e ▸ hπ (blind π t))
    simp [hist, blind, ih, obs, h1, h2]

theorem loss_term_nonneg (w : Fin K) (a : Act K) : 0 ≤ 1 - rew w a := by unfold rew; split_ifs <;> norm_num

/-- Any such rule, however it chooses and whatever it remembers, loses `(K-1)/2` on average. -/
theorem plausible_rules_lose (i : Bool) (π : Hist K → Act K) (hπ : ∀ h, PlausiblyOptimal (π h)) (N : ℕ) (hN : K ≤ N) :
    (K : ℝ) * (K - 1) / 2 ≤ ∑ w, loss i π w N := by
  classical
  have count : ∀ t, (K : ℝ) - (t + 1) ≤ ∑ w, (1 - rew w (π (hist i π w t))) := by
    intro t
    let seen : Finset (Act K) := (range (t + 1)).image fun s => π (blind π s)
    let U : Finset (Fin K) := univ.filter fun w => some w ∉ seen
    have hU : K ≤ U.card + (t + 1) := by
      have h1 : (univ.filter fun w : Fin K => ¬ some w ∉ seen).card ≤ seen.card :=
        card_le_card_of_injOn some (fun w hw => by simpa using hw) (Option.some_injective _).injOn
      have h2 : seen.card ≤ t + 1 := card_image_le.trans (card_range _).le
      have h3 := card_filter_add_card_filter_not (s := (univ : Finset (Fin K))) fun w => some w ∉ seen
      simp only [card_univ, Fintype.card_fin] at h3
      show K ≤ (univ.filter fun w => some w ∉ seen).card + (t + 1)
      omega
    have hone : ∀ w ∈ U, 1 - rew w (π (hist i π w t)) = 1 := by
      intro w hw
      have hn : ∀ s < t + 1, π (blind π s) ≠ some w := fun s hs e =>
        (mem_filter.mp hw).2 (mem_image.mpr ⟨s, mem_range.mpr hs, e⟩)
      rw [hist_eq_blind i π hπ w t fun s hs => hn s (hs.trans t.lt_succ_self)]
      simp [rew, hn t t.lt_succ_self]
    calc (K : ℝ) - (t + 1) ≤ U.card := by have : (K : ℝ) ≤ U.card + (t + 1) := by exact_mod_cast hU
                                          linarith
      _ = ∑ w ∈ U, (1 - rew w (π (hist i π w t))) := by rw [sum_congr rfl hone]; simp
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) fun w _ _ => loss_term_nonneg w _
  have tri : ∀ n : ℕ, ∑ t ∈ range n, ((K : ℝ) - (t + 1)) = n * K - n * (n + 1) / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
  calc (K : ℝ) * (K - 1) / 2 = ∑ t ∈ range K, ((K : ℝ) - (t + 1)) := by rw [tri]; ring
    _ ≤ ∑ t ∈ range K, ∑ w, (1 - rew w (π (hist i π w t))) := sum_le_sum fun t _ => count t
    _ ≤ ∑ t ∈ range N, ∑ w, (1 - rew w (π (hist i π w t))) :=
        sum_le_sum_of_subset_of_nonneg (range_subset_range.mpr hN) fun t _ _ => sum_nonneg fun w _ => loss_term_nonneg w _
    _ = _ := by simp only [loss]; rw [sum_comm]

/-- Probe first, then play what the probe showed. -/
def probeFirst (h : Hist K) : Act K := match h.getLast? with
  | none => none
  | some x => x.2.1

theorem probeFirst_hist (w : Fin K) : ∀ t, (hist true probeFirst w (t + 1)).getLast? = some (none, (some w, false))
  | 0 => by simp [hist, probeFirst, obs]
  | t + 1 => by rw [hist, List.getLast?_cons, probeFirst_hist w t]; rfl

theorem probeFirst_loss (w : Fin K) (N : ℕ) : loss true probeFirst w N ≤ 1 := by
  cases N with
  | zero => simp [loss]
  | succ N =>
    rw [loss, sum_range_succ', sum_eq_zero fun t _ => ?_]
    · simp [hist, probeFirst, rew]
    · rw [probeFirst, probeFirst_hist]; simp [rew]

/-- MAIN. Against a policy that is available to the agent, hence against the Bayes-adaptive optimum, every rule
restricted to plausibly optimal actions is worse by at least `(K-1)/2 - 1` in expected total return. `K` is free. -/
theorem gap_unbounded (hK : 0 < K) (π : Hist K → Act K) (hπ : ∀ h, PlausiblyOptimal (π h)) (N : ℕ) (hN : K ≤ N) :
    ((K : ℝ) - 1) / 2 - 1 ≤ (∑ w, loss true π w N) / K - (∑ w, loss true (probeFirst (K := K)) w N) / K := by
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have h1 : ((K : ℝ) - 1) / 2 ≤ (∑ w, loss true π w N) / K := by
    rw [le_div_iff₀ hK']; linarith [plausible_rules_lose true π hπ N hN]
  have h2 : (∑ w, loss true (probeFirst (K := K)) w N) / K ≤ 1 := by
    rw [div_le_one hK']
    exact (sum_le_sum fun w _ => probeFirst_loss w N).trans (by simp)
  linarith

end Probe
#print axioms Probe.probe_never_plausibly_optimal
#print axioms Probe.plausible_rules_lose
#print axioms Probe.probeFirst_loss
#print axioms Probe.gap_unbounded
