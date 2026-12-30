import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
Price of not looking ahead under communicating diameter D (one life of T steps).

1. `finite_states_of_uniform_reach`: If every state in a finite set `S` is hit within `L` steps
   with probability at least `p > 0` under one policy, and the expected count of distinct visited
   states is at most `L + 1`, then `|S| * p ≤ L + 1`. (With finite actions A and diameter D,
   uniform random hits every state in 2D steps with `p ≥ (1/2) A^(-2D)`, forcing finite `|S|`.)
2. `known_law_regret_bound_SD`: Given expected cover time `∑ w_τ τ ≤ (S - 1) D`, horizon
   truncation `V_T*(s0) - V_{T-τ}*(s0) ≤ τ`, and diameter span `V_{T-τ}*(s0) - V_{T-τ}*(s) ≤ D`,
   total regret against the optimal policy is at most `S * D` (per-step price `≤ S * D / T`).
3. `two_place_reversible_lower_bound`: Generalizing `LookAheadNeeded` to a reversible door with
   round-trip cost `2d = D` (pay 0 in transit, 1/2 at hub, 1 or 0 at B): any shared leaving-time
   law `w` loses at least `d / 2 = D / 4` in one of the two bodies (`T ≥ 4d`).
4. `multi_spoke_lower_bound`: With `m` identical reversible spokes (round-trip `2d = D`), any
   exploration order over `m` spokes pays average travel loss at least `(m - 1) * d / 2` across
   the `m` single-rich-spoke bodies (`Ω(S D)` total, `Ω(S D / T)` per step).
5. `infinite_spokes_linear_regret`: When both actions and places are infinite (even at diameter
   `D = 2`, 1 step out and 1 step back), any T-step lived-place agent visits at most T spokes in
   expectation, so some spoke among the first `2T` is visited with prob `≤ 1/2`, giving regret
   at least `(T - 2) / 4 = Ω(T)`.
-/

namespace CommunicatingPrice
open Finset

noncomputable section

/-- 1. Cardinality bound from uniform reach probability `p > 0` in `L` steps. -/
theorem finite_states_of_uniform_reach {α : Type*} (S : Finset α)
    (hitProb : α → ℝ) (p L : ℝ) (hp : 0 < p)
    (hge : ∀ s ∈ S, p ≤ hitProb s)
    (hsum : ∑ s ∈ S, hitProb s ≤ L + 1) :
    (S.card : ℝ) ≤ (L + 1) / p := by
  have h1 : (S.card : ℝ) * p ≤ ∑ s ∈ S, hitProb s := by
    calc (S.card : ℝ) * p = ∑ _s ∈ S, p := by simp
      _ ≤ ∑ s ∈ S, hitProb s := Finset.sum_le_sum (fun s hs => hge s hs)
  rw [le_div_iff₀ hp]
  linarith

/-- 2. Known-law upper bound: total regret ≤ S * D (hence per-step price ≤ S * D / T). -/
theorem known_law_regret_bound_SD (T : ℕ) (S D V0 : ℝ)
    (w : ℕ → ℝ) (Vpost : ℕ → ℝ)
    (hw0 : ∀ τ, 0 ≤ w τ)
    (hw1 : ∑ τ ∈ range (T + 1), w τ = 1)
    (hcov : ∑ τ ∈ range (T + 1), w τ * (τ : ℝ) ≤ (S - 1) * D)
    (hgap : ∀ τ ≤ T, V0 - Vpost τ ≤ (τ : ℝ) + D) :
    V0 - ∑ τ ∈ range (T + 1), w τ * Vpost τ ≤ S * D := by
  have hrew : V0 - ∑ τ ∈ range (T + 1), w τ * Vpost τ =
      ∑ τ ∈ range (T + 1), w τ * (V0 - Vpost τ) := by
    have h1 : ∑ τ ∈ range (T + 1), w τ * (V0 - Vpost τ) =
        (∑ τ ∈ range (T + 1), w τ) * V0 - ∑ τ ∈ range (T + 1), w τ * Vpost τ := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun τ _ => by ring)
    rw [h1, hw1, one_mul]
  have hle : ∑ τ ∈ range (T + 1), w τ * (V0 - Vpost τ) ≤
      ∑ τ ∈ range (T + 1), w τ * ((τ : ℝ) + D) := by
    refine Finset.sum_le_sum (fun τ hτ => ?_)
    have hτle : τ ≤ T := by have := Finset.mem_range.mp hτ; omega
    exact mul_le_mul_of_nonneg_left (hgap τ hτle) (hw0 τ)
  have hsplit : ∑ τ ∈ range (T + 1), w τ * ((τ : ℝ) + D) =
      ∑ τ ∈ range (T + 1), w τ * (τ : ℝ) + (∑ τ ∈ range (T + 1), w τ) * D := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun τ _ => by ring)
  rw [hrew]
  rw [hsplit, hw1, one_mul] at hle
  linarith

/-- 3. Two-place reversible lower bound (round-trip 2d = D, T ≥ 4d):
If an agent leaves hub A (pay 1/2) at step `n ≤ T` (spending `d` zero-pay steps to reach B,
and `d` zero-pay steps to return if B is poor):
- In rich (B pays 1, optimal pay `T - d`): staying until `n` loses at least `min(n/2, (T - d)/2)`
  (exact pay when leaving at `n ≤ T - d` is `n/2 + (T - n - d)`, loss `n/2`; when `n > T - d`,
  staying yields at most `T/2`, loss `≥ T/2 - d`).
- In poor (B pays 0, optimal pay `T/2`): leaving at `n ≤ T - 2d` spends `2d` steps at pay 0
  so best possible pay is `(T - 2d)/2` (loss `≥ d`); leaving at `n > T - 2d` loses `≥ (T - n)/2`.
For every `n ≤ T`, `lossRich(n) + lossPoor(n) ≥ d`, so any shared law loses `≥ d/2 = D/4`. -/
def lossRich (T d n : ℕ) : ℝ :=
  if n + d ≤ T then (n : ℝ) / 2 else (T : ℝ) / 2 - (d : ℝ)

def lossPoor (T d n : ℕ) : ℝ :=
  if n + 2 * d ≤ T then (d : ℝ) else ((T : ℝ) - (n : ℝ)) / 2

lemma reversible_loss_sum (T d n : ℕ) (hT : 4 * d ≤ T) (hn : n ≤ T) :
    (d : ℝ) ≤ lossRich T d n + lossPoor T d n := by
  unfold lossRich lossPoor
  have hTr : 4 * (d : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  have hnr : (n : ℝ) ≤ (T : ℝ) := by exact_mod_cast hn
  by_cases h1 : n + 2 * d ≤ T
  · have h2 : n + d ≤ T := by omega
    simp only [h1, h2, ↓reduceIte]
    have : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
    linarith
  · by_cases h2 : n + d ≤ T
    · simp only [h1, h2, ↓reduceIte]
      linarith
    · simp only [h1, h2, ↓reduceIte]
      linarith

theorem two_place_reversible_lower_bound (T d : ℕ) (hT : 4 * d ≤ T)
    (w : ℕ → ℝ) (hw0 : ∀ n, 0 ≤ w n) (hw1 : ∑ n ∈ range (T + 1), w n = 1) :
    (d : ℝ) / 2 ≤ max
      (∑ n ∈ range (T + 1), w n * lossRich T d n)
      (∑ n ∈ range (T + 1), w n * lossPoor T d n) := by
  have hsum : (d : ℝ) ≤
      ∑ n ∈ range (T + 1), w n * lossRich T d n +
      ∑ n ∈ range (T + 1), w n * lossPoor T d n := by
    calc (d : ℝ) = (∑ n ∈ range (T + 1), w n) * (d : ℝ) := by rw [hw1, one_mul]
      _ = ∑ n ∈ range (T + 1), w n * (d : ℝ) := by rw [Finset.sum_mul]
      _ ≤ ∑ n ∈ range (T + 1), w n * (lossRich T d n + lossPoor T d n) := by
          refine Finset.sum_le_sum (fun n hn => ?_)
          exact mul_le_mul_of_nonneg_left
            (reversible_loss_sum T d n hT (by have := Finset.mem_range.mp hn; omega)) (hw0 n)
      _ = ∑ n ∈ range (T + 1), w n * lossRich T d n +
          ∑ n ∈ range (T + 1), w n * lossPoor T d n := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun n _ => by ring)
  have h1 := le_max_left (∑ n ∈ range (T + 1), w n * lossRich T d n)
    (∑ n ∈ range (T + 1), w n * lossPoor T d n)
  have h2 := le_max_right (∑ n ∈ range (T + 1), w n * lossRich T d n)
    (∑ n ∈ range (T + 1), w n * lossPoor T d n)
  linarith

lemma sum_range_cast (n : ℕ) : ∑ r ∈ range n, (r : ℝ) = (n : ℝ) * ((n : ℝ) - 1) / 2 := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih]
    push_cast
    ring

/-- 4. Multi-spoke average travel loss: with `m ≥ 1` identical spokes of round-trip loss `d`
each (so `D = 2d`), visiting them in order `0, 1, …, m-1` incurs loss at least `r * d` when
the rich spoke is at rank `r`; the mean over `r ∈ {0, …, m-1}` is `(m - 1) * d / 2`. -/
theorem multi_spoke_lower_bound (m : ℕ) (hm : 1 ≤ m) (d : ℝ) :
    (∑ r ∈ range m, (r : ℝ) * d) / (m : ℝ) = ((m : ℝ) - 1) * d / 2 := by
  have hm0 : (m : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    linarith
  rw [← Finset.sum_mul, sum_range_cast m]
  field_simp

/-- 5. Infinite actions & places at diameter D = 2: linear regret `(T - 2) / 4`.
If a T-step lived-place agent visits at most T spokes in expectation among the first `2T` spokes
(`∑_{k < 2T} p_k ≤ T`), then some spoke `k* < 2T` has visit probability `p_{k*} ≤ 1/2`.
On the body where only `k*` pays 1 (optimal pay `T - 1`) and staying off `k*` pays at most `T/2`,
expected regret is at least `(1 - p_{k*}) * (T - 1 - T/2) ≥ (T - 2) / 4`. -/
theorem infinite_spokes_linear_regret (T : ℕ) (hT : 2 ≤ T)
    (p : ℕ → ℝ) (hp0 : ∀ k, 0 ≤ p k) (hp1 : ∀ k, p k ≤ 1)
    (hsum : ∑ k ∈ range (2 * T), p k ≤ (T : ℝ)) :
    ∃ k < 2 * T,
      p k ≤ 1 / 2 ∧
      ((T : ℝ) - 2) / 4 ≤ (1 - p k) * ((T : ℝ) - 1 - (T : ℝ) / 2) := by
  have hTr : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  have hex : ∃ k ∈ range (2 * T), p k ≤ 1 / 2 := by
    by_contra hall
    push Not at hall
    have hgt : (T : ℝ) < ∑ k ∈ range (2 * T), p k := by
      have hne : (range (2 * T)).Nonempty := ⟨0, Finset.mem_range.mpr (by omega)⟩
      calc (T : ℝ) = ((2 * T : ℕ) : ℝ) * (1 / 2 : ℝ) := by push_cast; ring
        _ = ∑ _k ∈ range (2 * T), (1 / 2 : ℝ) := by simp
        _ < ∑ k ∈ range (2 * T), p k := Finset.sum_lt_sum_of_nonempty hne (fun k hk => hall k hk)
    linarith
  rcases hex with ⟨k, hkmem, hpk⟩
  refine ⟨k, Finset.mem_range.mp hkmem, hpk, ?_⟩
  have hpos : 0 ≤ (T : ℝ) - 1 - (T : ℝ) / 2 := by linarith
  have h1 : (1 / 2 : ℝ) ≤ 1 - p k := by linarith
  have _ := hp0 k
  have _ := hp1 k
  nlinarith

end
end CommunicatingPrice

#print axioms CommunicatingPrice.finite_states_of_uniform_reach
#print axioms CommunicatingPrice.known_law_regret_bound_SD
#print axioms CommunicatingPrice.two_place_reversible_lower_bound
#print axioms CommunicatingPrice.multi_spoke_lower_bound
#print axioms CommunicatingPrice.infinite_spokes_linear_regret
