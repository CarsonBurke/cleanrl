import BamdpFarHalves
import BamdpOwnWay

/-!
# Halves and links in one unit, and lengths past what was lived. Checks by an independent reader

* `halves_totals`, `halves_totals_tight`: claims as totals, `e` pays in each equation: halves are off by at most `(m - 1) e`, and can be. `Bamdp.FarHalves.links_error` gives `m e` for links. So in one unit the cut makes no difference; the `log₂ m` comes from `e` in the mean at length `m` being `m e` in pays.
* `closed_pins`: if keys come back, so that every key reached was also left, single links pin the claim at every length, those past the whole record too. `Bamdp.FarHalves.open_end` is of claims that may differ at each moment.
* `rest_tight`: the bound of `Bamdp.OwnWay.rest_of_mix` is reached, for any weights.
-/

namespace Bamdp
namespace HalvesChecks
open Finset FarHalves

theorem halves_totals {C : ℕ → ℕ → ℝ} {r : ℕ → ℝ} {e : ℝ} (one : ∀ t, C t 1 = r t) (half : ∀ k t, |C t (2 ^ (k + 1)) - (C t (2 ^ k) + C (t + 2 ^ k) (2 ^ k))| ≤ e) : ∀ k t : ℕ, |C t (2 ^ k) - total r t (2 ^ k)| ≤ (2 ^ k - 1) * e
  | 0, t => by simp [total, one t]
  | k + 1, t => by
    have a := abs_le.1 (halves_totals one half k t)
    have b := abs_le.1 (halves_totals one half k (t + 2 ^ k))
    have c := abs_le.1 (half k t)
    have g : total r t (2 ^ (k + 1)) = total r t (2 ^ k) + total r (t + 2 ^ k) (2 ^ k) := by rw [← total_add]; congr 1; ring
    have h : ((2:ℝ) ^ (k + 1) - 1) * e = 2 * ((2 ^ k - 1) * e) + e := by ring
    rw [g, h, abs_le]; constructor <;> linarith [a.1, a.2, b.1, b.2, c.1, c.2]

theorem halves_totals_tight (e : ℝ) : ∃ C : ℕ → ℕ → ℝ, (∀ t, C t 1 = 0) ∧ (∀ k t, C t (2 ^ (k + 1)) - (C t (2 ^ k) + C (t + 2 ^ k) (2 ^ k)) = e) ∧ ∀ k t : ℕ, C t (2 ^ k) = (2 ^ k - 1) * e :=
  ⟨fun _ m => (m - 1) * e, fun _ => by simp, fun k t => by push_cast; ring, fun k t => by push_cast; ring⟩

/-- `κ` the key at each moment, act included; `w c t` the weight of moment `t` in the equation of key `c`. -/
theorem closed_pins {K : Type*} (N : ℕ) (κ : ℕ → K) (r : ℕ → ℝ) (w : K → ℕ → ℝ) (closed : ∀ t < N, ∃ s < N, κ (t + 1) = κ s) {T T' : ℕ → K → ℝ} (none : ∀ c, T 0 c = 0) (none' : ∀ c, T' 0 c = 0)
    (link : ∀ m, ∀ s < N, T (m + 1) (κ s) = ∑ t ∈ range N, w (κ s) t * (r t + T m (κ (t + 1)))) (link' : ∀ m, ∀ s < N, T' (m + 1) (κ s) = ∑ t ∈ range N, w (κ s) t * (r t + T' m (κ (t + 1)))) (m : ℕ) : ∀ s < N, T m (κ s) = T' m (κ s) := by
  induction m with
  | zero => intro s _; rw [none, none']
  | succ m ih =>
    intro s hs
    rw [link m s hs, link' m s hs]
    refine sum_congr rfl fun t ht => ?_
    obtain ⟨u, hu, e⟩ := closed t (mem_range.1 ht)
    rw [e, ih u hu]

theorem rest_tight {ι : Type*} [Fintype ι] (a : ι → ℝ) {ε : ℝ} (hε : 0 ≤ ε) : ∃ (p : ι → ℝ) (P : ℝ), (∀ i, |p i - 0| ≤ ε) ∧ |P - 0| ≤ ε ∧ |P - ∑ i, a i * p i| = ε * (1 + ∑ i, |a i|) := by
  refine ⟨fun i => if 0 ≤ a i then -ε else ε, ε, fun i => ?_, by simp [abs_of_nonneg hε], ?_⟩
  · dsimp only; split_ifs <;> simp [abs_of_nonneg hε]
  · have e : ∑ i, a i * (if 0 ≤ a i then -ε else ε) = -(ε * ∑ i, |a i|) := by
      rw [mul_sum, ← sum_neg_distrib]
      refine sum_congr rfl fun i _ => ?_
      split_ifs with h
      · rw [abs_of_nonneg h]; ring
      · rw [abs_of_neg (not_le.1 h)]; ring
    have h : 0 ≤ ∑ i, |a i| := sum_nonneg fun i _ => abs_nonneg _
    rw [e, abs_of_nonneg (by nlinarith [mul_nonneg hε h])]; ring
end HalvesChecks
end Bamdp

#print axioms Bamdp.HalvesChecks.halves_totals
#print axioms Bamdp.HalvesChecks.halves_totals_tight
#print axioms Bamdp.HalvesChecks.closed_pins
#print axioms Bamdp.HalvesChecks.rest_tight
