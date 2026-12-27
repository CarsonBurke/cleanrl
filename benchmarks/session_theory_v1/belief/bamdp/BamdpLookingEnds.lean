import BamdpFromFresh

/-!
# When looking ends, by the return alone

A body at rest, some turns left, sureness `P` of what is hidden. Each turn not knowing costs `h / P`. Departures `w` over the life cost `a |w|²`, and what the body makes of them, `G w`, tells `κ (G w)²` at each place. `gain` is what a plan brings beside resting.

* `ended_iff`: no departure whatever pays, of any size or shape, exactly when `κ h ∑ news(w) ≤ a P² |w|²` for all `w`: when the first news a small one brings is worth less than its price. So it is enough to try small ones.
* `stays_ended`: once so, it stays so, surer and with fewer turns left.

**Reading.** Nothing need be put in to end looking. It ends because news is worth less the more is known (`1 / P²`) and the fewer turns are left to use it. For a body that carries nothing the edge is near `P = √(κ h n / a)`, a result and not a threshold: the reader's exact backward pass departed below 2.95, 6.94 and 13.84 with 10, 50 and 200 turns left, beside 3.16, 7.07 and 14.14.

## Limits

* One hidden number. With several that go together, being surer of ALL can make a look pay that didn't (the reader's case, in THEORY.md). An agent's own rest can't bring that on, as then nothing changes, but news it didn't make can.
* What is hidden stands still. If it moves, `P` falls and looking comes back, as it should.
* An endless life with nothing to make late turns count less never meets the condition.
* Beside plans set ahead, from rest. Away from rest departures also touch what the state itself brings.
-/

namespace Bamdp
namespace LookingEnds

open Finset Matrix

variable {S T : Type*} [Fintype T]

/-- What departures `w` have shown by turn `j`: `past j` are the places news has come from by then. -/
def news (G : Matrix S T ℝ) (past : S → Finset S) (w : T → ℝ) (j : S) : ℝ := ∑ i ∈ past j, (G *ᵥ w) i ^ 2

/-- What a plan brings beside rest over the turns `left`: less doubt at each, `h` over the sureness, less the price. -/
noncomputable def gain (G : Matrix S T ℝ) (past : S → Finset S) (left : Finset S) (a h κ P : ℝ) (w : T → ℝ) : ℝ := ∑ j ∈ left, h * (P⁻¹ - (P + κ * news G past w j)⁻¹) - a * (w ⬝ᵥ w)

variable {G : Matrix S T ℝ} {past : S → Finset S} {left : Finset S} {a h κ P : ℝ}

theorem news_nonneg (w : T → ℝ) (j : S) : 0 ≤ news G past w j := sum_nonneg fun _ _ => sq_nonneg _

theorem less {x : ℝ} (P0 : 0 < P) (x0 : 0 ≤ x) : P⁻¹ - (P + x)⁻¹ = x / (P * (P + x)) := by
  have : 0 < P + x := by linarith
  field_simp; ring

/-- **Looking has ended exactly when** the news a small departure brings is worth less than its price. -/
theorem ended_iff (h0 : 0 ≤ h) (κ0 : 0 ≤ κ) (P0 : 0 < P) :
    (∀ w, gain G past left a h κ P w ≤ 0) ↔ ∀ w, κ * h * ∑ j ∈ left, news G past w j ≤ a * P ^ 2 * (w ⬝ᵥ w) := by
  constructor
  · intro rest w
    by_contra! more
    set N := ∑ j ∈ left, news G past w j with hN
    have N0 : 0 ≤ N := sum_nonneg fun j _ => news_nonneg w j
    -- a departure `e` times as large, `e² = s`
    have small : ∀ s : ℝ, 0 < s → κ * h * N * P ≤ a * P ^ 2 * (w ⬝ᵥ w) * (P + κ * N * s) := fun s s0 => by
      have g := rest (√s • w)
      have n : ∀ j, news G past (√s • w) j = s * news G past w j := fun j => by
        unfold news
        rw [mul_sum]
        refine sum_congr rfl fun i _ => ?_
        rw [mulVec_smul, Pi.smul_apply, smul_eq_mul, mul_pow, Real.sq_sqrt s0.le]
      unfold gain at g
      rw [dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_assoc (√s), Real.mul_self_sqrt s0.le] at g
      have low : ∑ j ∈ left, h * (κ * (s * news G past w j) / (P * (P + κ * N * s))) ≤ ∑ j ∈ left, h * (P⁻¹ - (P + κ * news G past (√s • w) j)⁻¹) := sum_le_sum fun j hj => by
        have nj := news_nonneg (G := G) (past := past) w j
        have le : news G past w j ≤ N := single_le_sum (f := fun j => news G past w j) (fun j _ => news_nonneg w j) hj
        rw [n, less P0 (by positivity)]
        refine mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (by positivity) (by positivity) (mul_le_mul_of_nonneg_left ?_ P0.le)) h0
        have := mul_le_mul_of_nonneg_left le (mul_nonneg κ0 s0.le)
        linarith
      have e : ∑ j ∈ left, h * (κ * (s * news G past w j) / (P * (P + κ * N * s))) = s * (κ * h * N / (P * (P + κ * N * s))) := by
        generalize P * (P + κ * N * s) = B
        rw [hN, mul_sum, sum_div, mul_sum]
        exact sum_congr rfl fun j _ => by ring
      rw [e] at low
      have g' : s * (κ * h * N / (P * (P + κ * N * s))) ≤ s * (a * (w ⬝ᵥ w)) := by linarith
      have g'' := le_of_mul_le_mul_left g' s0
      have : 0 < P + κ * N * s := by positivity
      rw [div_le_iff₀ (by positivity)] at g''
      have := mul_le_mul_of_nonneg_left g'' P0.le
      linarith
    -- let it get small
    set A := a * P ^ 2 * (w ⬝ᵥ w) with hA
    have D : 0 < (κ * h * N - A) * P := mul_pos (by linarith) P0
    have s0 : 0 < (κ * h * N - A) * P / (2 * (|A| * (κ * N) + 1)) := by positivity
    have := small _ s0
    set s := (κ * h * N - A) * P / (2 * (|A| * (κ * N) + 1)) with hs
    have b1 : A * (κ * N * s) ≤ |A| * (κ * N) * s := by
      have := mul_le_mul_of_nonneg_right (le_abs_self A) (show 0 ≤ κ * N * s by positivity)
      linarith
    have b2 : (|A| * (κ * N) + 1) * s = (κ * h * N - A) * P / 2 := by rw [hs]; field_simp
    linarith
  · intro few w
    have up : ∑ j ∈ left, h * (P⁻¹ - (P + κ * news G past w j)⁻¹) ≤ ∑ j ∈ left, h * (κ * news G past w j / P ^ 2) := sum_le_sum fun j _ => by
      have nj := news_nonneg (G := G) (past := past) w j
      rw [less P0 (by positivity)]
      refine mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (by positivity) (by positivity) ?_) h0
      have : 0 ≤ P * (κ * news G past w j) := by positivity
      linarith
    have e : ∑ j ∈ left, h * (κ * news G past w j / P ^ 2) = κ * h * (∑ j ∈ left, news G past w j) / P ^ 2 := by rw [mul_sum, sum_div]; exact sum_congr rfl fun j _ => by ring
    have f : κ * h * (∑ j ∈ left, news G past w j) / P ^ 2 ≤ a * (w ⬝ᵥ w) := by rw [div_le_iff₀ (by positivity)]; linarith [few w]
    unfold gain
    linarith

/-- **And stays ended**, surer and with less of life left. -/
theorem stays_ended (a0 : 0 ≤ a) (h0 : 0 ≤ h) (κ0 : 0 ≤ κ) (P0 : 0 < P) (rest : ∀ w, gain G past left a h κ P w ≤ 0) {left' : Finset S} (later : left' ⊆ left) {P' : ℝ} (surer : P ≤ P') (w : T → ℝ) :
    gain G past left' a h κ P' w ≤ 0 := by
  refine (ended_iff h0 κ0 (P0.trans_le surer)).2 (fun w => ?_) w
  have W : 0 ≤ w ⬝ᵥ w := sum_nonneg fun i _ => mul_self_nonneg _
  calc κ * h * ∑ j ∈ left', news G past w j ≤ κ * h * ∑ j ∈ left, news G past w j := mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg later fun j _ _ => news_nonneg w j) (by positivity)
    _ ≤ a * P ^ 2 * (w ⬝ᵥ w) := (ended_iff h0 κ0 P0).1 rest w
    _ ≤ a * P' ^ 2 * (w ⬝ᵥ w) := by gcongr

end LookingEnds
end Bamdp
#print axioms Bamdp.LookingEnds.ended_iff
#print axioms Bamdp.LookingEnds.stays_ended
