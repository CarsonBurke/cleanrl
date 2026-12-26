import BamdpCommonLaw
import BamdpLift
/-!
# One agent for every common lift

`lift_known` in `BamdpLift` cuts phases by a lift `g` that is known; `lift_unknown` pays for each phase. Neither is needed.

* `abel`: whoever loses at most `c` times as much as another up to every horizon does so under every weight on the episodes that does not rise.
* `lift_all`: there is one agent that goes on from its saved states, does not know `g`, and loses at most `4 (1 + e)` times what any agent loses, for every `g` that does not rise.
  Its phases are cut where the least possible loss of a life of that length has doubled.

What it does not say. The agent has to know the least expected loss at every horizon, and it is fed what practice shows with the lift divided out: an agent that sees lifted losses only would have to tell the lift from practice.
The law of practice is known, skills are independent, and the lift comes with every episode, whatever is done in it.

Written by the independent reader of `BamdpLift`.
-/
open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace LiftAll
open Finset Price CommonLaw Lift

/-- A constant at every horizon is a constant under every weight that does not rise. -/
lemma abel {l e g : ℕ → ℝ} {c : ℝ} (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) {N : ℕ} (h : ∀ T ≤ N, ∑ t ∈ range T, l t ≤ c * ∑ t ∈ range T, e t) :
    ∑ t ∈ range N, g t * l t ≤ c * ∑ t ∈ range N, g t * e t := by
  have key : ∀ n ≤ N, g n * (c * ∑ t ∈ range n, e t - ∑ t ∈ range n, l t) ≤ c * ∑ t ∈ range n, g t * e t - ∑ t ∈ range n, g t * l t := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      intro hn
      have h1 := ih (by omega)
      have h2 := h (n + 1) hn
      have h3 := mul_le_mul_of_nonneg_right (hg (Nat.le_succ n)) (sub_nonneg.2 h2)
      refine h3.trans ?_
      simp only [sum_range_succ]
      nlinarith
  have h1 := key N le_rfl
  have h2 := mul_nonneg (g0 N) (sub_nonneg.2 (h N le_rfl))
  linarith

variable {I O : Type*} [Nonempty O] [Fintype I] [Nonempty I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ}
  {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ}

/-- An agent that in phase `k` catches up with rule `r k` loses in the `u`-th episode of the phase no more than that rule started afresh. -/
lemma phase_agent [Nonempty (∀ i, E i)] (hS : Saves A best) {s : ℕ → ℕ} (hs : Monotone s) (ph : ℕ → ℕ) (hph : ∀ k t, s k ≤ t → t < s (k + 1) → ph t = k)
    (r : ℕ → List ((I × Bool) × O) → I × Bool) : ∃ σ : List ((I × Bool) × O) → I × Bool, ∀ k u, s k + u < s (k + 1) → above A best σ (s k + u) ≤ above A best (r k) u := by
  obtain ⟨ω0⟩ := ‹Nonempty (∀ i, E i)›
  let σ : List ((I × Bool) × O) → I × Bool := fun H => catchUp A (r (ph H.length)) ω0 (s (ph H.length)) H
  refine ⟨σ, fun k u hu => ?_⟩
  let σ' : List ((I × Bool) × O) → I × Bool := fun H => if H.length < s k then σ H else catchUp A (r k) ω0 (s k) H
  have same : ∀ ω t, t < s (k + 1) → σ (hist (sees A) σ' ω t) = σ' (hist (sees A) σ' ω t) := fun ω t ht => by
    simp only [σ']
    split_ifs with h
    · rfl
    · rw [hist_length] at h; simp only [σ, hist_length, hph k t (not_lt.1 h) ht]
  have hh : ∀ ω t, t < s (k + 1) → hist (sees A) σ ω t = hist (sees A) σ' ω t := fun ω t => by
    induction t with
    | zero => intro _; rfl
    | succ t ih => intro ht; rw [hist, hist, ih (by omega), same ω t (by omega)]
  refine sub_le_sub_right (integral_mono (lost_nice (A := A) hS.mem _).int (lost_nice (A := A) hS.mem _).int fun ω => ?_) _
  have h1 : lost A best σ ω (s k + u) = lost A best σ' ω (s k + u) := by rw [lost, lost, hh ω _ hu, same ω _ hu]
  refine h1.trans_le (lost_catchUp (ω0 := ω0) hS (fun t => ?_) u)
  simp only [σ', hist_length]; rw [ite_eq_right (by omega)]

/-- **One agent for every lift.** Known law. The agent does not know `g`, does not forget, and does not depend on `g`: at most `4 (1 + e)` times the lifted loss of any agent, for every `g` that does not rise. -/
theorem lift_all [Nonempty (∀ i, E i)] (hS : Saves A best) (hB : 0 ≤ B) (N : ℕ) : ∃ σ : List ((I × Bool) × O) → I × Bool, ∀ g : ℕ → ℝ, Antitone g → (∀ t, 0 ≤ g t) → ∀ told : List ((I × Bool) × O) → I × Bool,
    ∑ t ∈ range N, g t * above A best σ t ≤ 4 * (1 + Real.exp 1) * ∑ t ∈ range N, g t * above A best told t := by
  set c : ℝ := 1 + Real.exp 1 with hc
  have c0 : 0 < c := by positivity
  have ab : ∀ (τ : List ((I × Bool) × O) → I × Bool) t, 0 ≤ above A best τ t := fun τ t => sub_nonneg.2 (floor_le_loss hS hB τ t)
  have ex : ∀ T : ℕ, ∃ r, 0 < T → Rule best (fun i => keptPrice (A i) (T / (T + 1)) (best i)) r := fun T => by
    by_cases hT : 0 < T
    · obtain ⟨h0, h1, -⟩ := life_discount hT
      obtain ⟨r, hr⟩ := rule_exists (best := best) (g := fun i => keptPrice (A i) (T / (T + 1)) (best i)) fun i h => (priceOf_mem h0 h1 hB (hS.mem i) (owe_plans h0 h1 hB (hS.mem i)) h).2
      exact ⟨r, fun _ => hr⟩
    · exact ⟨fun _ => (Classical.arbitrary I, true), fun h => absurd h hT⟩
  choose r hr using ex
  let S : (List ((I × Bool) × O) → I × Bool) → ℕ → ℝ := fun τ T => ∑ t ∈ range T, above A best τ t
  have S0 : ∀ τ T, 0 ≤ S τ T := fun τ T => sum_nonneg fun t _ => ab τ t
  have : Nonempty (List ((I × Bool) × O) → I × Bool) := ⟨r 0⟩
  let V : ℕ → ℝ := fun T => ⨅ τ, S τ T
  have bdd : ∀ T, BddBelow (Set.range fun τ => S τ T) := fun T => ⟨0, by rintro _ ⟨τ, rfl⟩; exact S0 τ T⟩
  have Vle : ∀ τ T, V T ≤ S τ T := fun τ T => ciInf_le (bdd T) τ
  have V0 : ∀ T, 0 ≤ V T := fun T => le_ciInf fun τ => S0 τ T
  have Vm : Monotone V := fun a b hab => le_ciInf fun τ => (Vle τ a).trans (sum_le_sum_of_subset_of_nonneg (range_mono hab) fun t _ _ => ab τ t)
  have rV : ∀ T, S (r T) T ≤ c * V T := fun T => by
    rw [← div_le_iff₀' c0]
    refine le_ciInf fun τ => ?_
    rw [div_le_iff₀' c0]
    rcases Nat.eq_zero_or_pos T with rfl | hT
    · simp [S]
    · exact kept_const_exp hS hB hT (hr T hT) τ
  -- it is enough to be good at every horizon
  suffices h : ∃ σ, ∀ T ≤ N, S σ T ≤ 4 * c * V T by
    obtain ⟨σ, hσ⟩ := h
    exact ⟨σ, fun g hg g0 told => abel hg g0 fun T hT => (hσ T hT).trans (mul_le_mul_of_nonneg_left (Vle told T) (by positivity))⟩
  by_cases hV : V N ≤ 0
  · refine ⟨r N, fun T hT => ?_⟩
    have h1 : S (r N) T ≤ S (r N) N := sum_le_sum_of_subset_of_nonneg (range_mono hT) fun t _ _ => ab _ t
    have h2 := rV N
    have h3 := mul_nonneg (by positivity : 0 ≤ 4 * c) (V0 T)
    nlinarith
  have hex : ∃ T, 0 < V T := ⟨N, not_le.1 hV⟩
  set T0 := Nat.find hex
  set v := V T0 with hv
  have v0 : 0 < v := Nat.find_spec hex
  have hT0 : T0 ≤ N := Nat.find_min' hex (not_le.1 hV)
  have vle : ∀ T, 0 < V T → v ≤ V T := fun T h => Vm (Nat.find_min' hex h)
  let a : ℕ → ℝ := fun j => if j = 0 then 0 else v * 2 ^ (j - 1)
  let L : ℕ → ℕ := fun j => Nat.findGreatest (fun T => V T ≤ a j) N
  have a0 : ∀ j, 0 ≤ a j := fun j => by simp only [a]; split_ifs <;> positivity
  have V00 : V 0 ≤ 0 := (Vle (r 0) 0).trans (by simp [S])
  have hL : ∀ j, V (L j) ≤ a j := fun j => Nat.findGreatest_spec (P := fun T => V T ≤ a j) (Nat.zero_le N) (V00.trans (a0 j))
  have L1 : ∀ j, 1 ≤ L (j + 1) := fun j => by
    have h1 : T0 ≤ L (j + 1) := Nat.le_findGreatest hT0 (by
      simp only [a, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
      exact le_mul_of_one_le_right v0.le (one_le_pow₀ one_le_two))
    have h2 : T0 ≠ 0 := fun h => by rw [hv, h] at v0; linarith
    omega
  let s : ℕ → ℕ := fun k => ∑ i ∈ range k, L i
  have ss : ∀ k, s (k + 1) = s k + L k := fun k => sum_range_succ _ _
  have sm : Monotone s := monotone_nat_of_le_succ fun k => by rw [ss]; exact Nat.le_add_right _ _
  have sk : ∀ k, k ≤ s (k + 1) := fun k => by
    induction k with
    | zero => exact Nat.zero_le _
    | succ k ih => rw [ss]; have := L1 k; omega
  let ph : ℕ → ℕ := fun t => Nat.findGreatest (fun k => s k ≤ t) (t + 1)
  have ph1 : ∀ t, s (ph t) ≤ t := fun t => Nat.findGreatest_spec (P := fun k => s k ≤ t) (Nat.zero_le _) (by simp [s])
  have hph : ∀ k t, s k ≤ t → t < s (k + 1) → ph t = k := fun k t h1 h2 => by
    have h3 : k ≤ t + 1 := by
      rcases k with _ | k
      · omega
      · have := sk k; omega
    refine le_antisymm ?_ (Nat.le_findGreatest h3 h1)
    by_contra h4
    exact absurd ((sm (Nat.succ_le_of_lt (not_le.1 h4))).trans (ph1 t)) (not_le.2 h2)
  have ph2 : ∀ t, t < s (ph t + 1) := fun t => by
    by_contra h1
    have h2 : ph t + 1 ≤ t + 1 := by have := sk (ph t); omega
    have := Nat.le_findGreatest (P := fun k => s k ≤ t) h2 (not_lt.1 h1)
    change ph t + 1 ≤ ph t at this; omega
  obtain ⟨σ, hσ⟩ := phase_agent hS sm ph hph fun k => r (L k)
  refine ⟨σ, fun T hT => ?_⟩
  -- whole phases
  have whole : ∀ k, S σ (s k) ≤ c * ∑ i ∈ range k, a i := fun k => by
    induction k with
    | zero => simp [S, s]
    | succ k ih =>
      have h1 : S σ (s (k + 1)) = S σ (s k) + ∑ u ∈ range (L k), above A best σ (s k + u) := by simp only [S, ss, sum_range_add]
      have h2 : ∑ u ∈ range (L k), above A best σ (s k + u) ≤ S (r (L k)) (L k) := sum_le_sum fun u hu => hσ k u (by rw [ss]; have := mem_range.1 hu; omega)
      have h3 := (rV (L k)).trans (mul_le_mul_of_nonneg_left (hL k) c0.le)
      rw [h1, sum_range_succ, mul_add]; linarith
  have asum : ∀ k, ∑ i ∈ range (k + 1), a i = v * (2 ^ k - 1) := fun k => by
    induction k with
    | zero => simp [a]
    | succ k ih => rw [sum_range_succ, ih]; simp only [a, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]; ring
  rcases Nat.eq_zero_or_pos T with rfl | hT1
  · simpa [S] using mul_nonneg (by positivity : 0 ≤ 4 * c) (V0 0)
  set k := ph (T - 1) with hk
  have h1 : s k ≤ T - 1 := ph1 _
  have h2 : T - 1 < s (k + 1) := ph2 _
  have h3 : S σ T ≤ c * (v * (2 ^ k - 1)) := by
    rw [← asum]
    exact (sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun t _ _ => ab σ t).trans (whole (k + 1))
  refine h3.trans ?_
  have hVT : k ≠ 0 → a (k - 1) < V T := fun hk0 => by
    have h4 : s k = s (k - 1) + L (k - 1) := by rw [← ss]; congr 1; omega
    by_contra h5
    have := Nat.le_findGreatest (P := fun T => V T ≤ a (k - 1)) hT (not_lt.1 h5)
    change T ≤ L (k - 1) at this; omega
  rcases hk2 : k with _ | _ | j
  · simpa using mul_nonneg (by positivity : 0 ≤ 4 * c) (V0 T)
  · have h4 := hVT (by omega)
    rw [hk2] at h4; simp only [a] at h4
    have h5 := vle T (by simpa using h4)
    norm_num
    nlinarith [mul_le_mul_of_nonneg_left h5 c0.le, mul_nonneg c0.le (V0 T)]
  · have h4 := hVT (by omega)
    rw [hk2] at h4
    simp only [a, Nat.add_sub_cancel, Nat.succ_ne_zero, ite_false] at h4
    have h5 := mul_le_mul_of_nonneg_left h4.le c0.le
    have h6 : c * (v * (2 ^ (j + 1 + 1) - 1)) ≤ 4 * (c * (v * 2 ^ j)) := by
      have : 0 ≤ c * v := by positivity
      rw [pow_succ, pow_succ]; nlinarith
    linarith

end LiftAll
end Practice
end Bamdp
#print axioms Bamdp.Practice.LiftAll.lift_all
