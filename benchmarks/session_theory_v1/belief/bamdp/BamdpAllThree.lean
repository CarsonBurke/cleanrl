import BamdpCriticDriesUp

/-!
# Spread, critic and use, all learning at once

`BamdpInRatio` has the use learn while the spread follows the true slope; `BamdpCriticDriesUp` has a critic learn a gain that stands still. Here all three move. `u = e^l` is what is shown, `c` the use of it, `θ` the gain the critic holds for a departure in units of the agent's spread. The true gain is what the use makes of the news now, `u b (2 c - c² (1 + 2 u))` (`true_gain`), so at no use there is none for the critic to find.

* `rises`: `l + (r / (2 ρ)) θ - (r / 4) (1 - c)²` rises at `r u ((b - a) - b u (c + c²))`: whatever the critic holds, and however far it lags.
* `kept_off`: so if looking pays when used in full (`a < b`) and use begins between 0 and 1, then as long as `u` hasn't passed `(b - a) / (2 b)` it is above `e^m`, for any `m ≤ l₀` with `m + (r / (2 ρ)) (a e^m - θ₀) + r / 4 ≤ l₀`.

**Reading.** What each learner still lacks adds to what the LOG of the spread can lose: `e^{-r/4}` for the use, about `e^{-r a u₀ / (2 ρ)}` for the critic. No learner need wait for another, and no stages are called for.

## Limits

* Up to the first time `u` passes `(b - a) / (2 b)`; beyond, nothing is said, nor how long it takes to get there.
* In numbers (3000 draws of `a`, both speeds and a start below that level, no use and no gain held to begin with) the bound was never broken; 87% passed the level by the end, the rest were still on the way: `BamdpActorReads.gets_there` rules out staying under any lower level, by the same sum.
* The use follows its true slope; read from the critic, `BamdpActorReads`. No noise in any of the three. One way, the idealised loss, a flow.
-/

namespace Bamdp
namespace AllThree

open Set

/-- `OffTheEdge.stays` for a while. -/
theorem stays {f f' : ℝ → ℝ} {m T : ℝ} (d : ∀ t ∈ Icc 0 T, HasDerivAt f (f' t) t) (start : m ≤ f 0) (up : ∀ t ∈ Icc 0 T, f t < m → 0 ≤ f' t) {t : ℝ} (ht : t ∈ Icc 0 T) : m ≤ f t := by
  by_contra! low
  have cont : ContinuousOn f (Icc 0 t) := fun s hs => (d s ⟨hs.1, hs.2.trans ht.2⟩).continuousAt.continuousWithinAt
  have comp : IsCompact (Icc 0 t ∩ f ⁻¹' Ici m) := isCompact_Icc.of_isClosed_subset (cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici) inter_subset_left
  obtain ⟨s, ⟨hs, ms⟩, last⟩ := comp.exists_isGreatest ⟨0, ⟨le_rfl, ht.1⟩, start⟩
  have mono : MonotoneOn f (Icc s t) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc s t) (cont.mono (Icc_subset_Icc_left hs.1)) (f' := f') (fun x hx => ?_) (fun x hx => ?_)
    · rw [interior_Icc] at hx
      exact (d x ⟨hs.1.trans hx.1.le, hx.2.le.trans ht.2⟩).hasDerivWithinAt
    · rw [interior_Icc] at hx
      refine up x ⟨hs.1.trans hx.1.le, hx.2.le.trans ht.2⟩ ?_
      by_contra! h
      exact absurd (last ⟨⟨hs.1.trans hx.1.le, hx.2.le⟩, h⟩) (not_le.2 hx.1)
  exact absurd (ms.trans (mono (left_mem_Icc.2 hs.2) (right_mem_Icc.2 hs.2) hs.2)) (not_le.2 low)

/-- The gain is what looking saves of the loss: `b` less what is lost with it, price aside, by the slope in `u`. -/
theorem true_gain (b u c : ℝ) : HasDerivAt (fun x => b - TrapAtEdge.lost 0 b x c) (b * (2 * c - c ^ 2 * (1 + 2 * u))) u := by
  convert (OffTheEdge.slopes 0 b u c).1.const_sub b using 1
  ring

variable {a b r ρ T : ℝ} {l θ c : ℝ → ℝ}

/-- **What only rises.** -/
theorem rises (ρ0 : 0 < ρ) {t : ℝ} (dl : HasDerivAt l (r * (θ t - Real.exp (l t) * a)) t)
    (dθ : HasDerivAt θ (2 * ρ * (Real.exp (l t) * (b * (2 * c t - c t ^ 2 * (1 + 2 * Real.exp (l t)))) - θ t)) t)
    (dc : HasDerivAt c (2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t)))) t) :
    HasDerivAt (fun x => l x + r / (2 * ρ) * θ x - r / 4 * (1 - c x) ^ 2) (r * Real.exp (l t) * (b - a - b * Real.exp (l t) * (c t + c t ^ 2))) t := by
  convert (dl.add (dθ.const_mul (r / (2 * ρ)))).sub (((dc.const_sub 1).pow 2).const_mul (r / 4)) using 1
  field_simp
  norm_num
  ring

/-- **None of the three need wait.** -/
theorem kept_off (a0 : 0 ≤ a) (b0 : 0 < b) (r0 : 0 ≤ r) (ρ0 : 0 < ρ) (dl : ∀ t ∈ Icc 0 T, HasDerivAt l (r * (θ t - Real.exp (l t) * a)) t)
    (dθ : ∀ t ∈ Icc 0 T, HasDerivAt θ (2 * ρ * (Real.exp (l t) * (b * (2 * c t - c t ^ 2 * (1 + 2 * Real.exp (l t)))) - θ t)) t)
    (dc : ∀ t ∈ Icc 0 T, HasDerivAt c (2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t)))) t) (c0 : 0 ≤ c 0) (c1 : c 0 ≤ 1)
    (small : ∀ t ∈ Icc 0 T, 2 * b * Real.exp (l t) ≤ b - a) {m : ℝ} (hm : m ≤ l 0) (start : m + r / (2 * ρ) * (a * Real.exp m - θ 0) + r / 4 ≤ l 0) {t : ℝ} (ht : t ∈ Icc 0 T) :
    Real.exp m ≤ Real.exp (l t) := by
  have k0 : 0 ≤ r / (2 * ρ) := by positivity
  have lo : ∀ s ∈ Icc 0 T, 0 ≤ c s := fun s hs => stays dc c0 (fun x _ h => by
    have p := Real.exp_pos (l x)
    have q : 0 ≤ 1 - c x * (1 + Real.exp (l x)) := by nlinarith
    positivity) hs
  have hi : ∀ s ∈ Icc 0 T, c s ≤ 1 := fun s hs => by
    have := stays (f := fun x => -c x) (m := -1) (fun x hx => (dc x hx).neg) (by simpa using c1) (fun x _ h => by
      have p := Real.exp_pos (l x)
      have h' : 1 < c x := by simpa using h
      have q : 0 ≤ c x * (1 + Real.exp (l x)) - 1 := by nlinarith
      have : 0 ≤ 2 * b * Real.exp (l x) * (c x * (1 + Real.exp (l x)) - 1) := by positivity
      linarith) hs
    simpa using this
  have P : ∀ s ∈ Icc 0 T, l 0 + r / (2 * ρ) * θ 0 - r / 4 * (1 - c 0) ^ 2 ≤ l s + r / (2 * ρ) * θ s - r / 4 * (1 - c s) ^ 2 := fun s hs =>
    stays (f := fun x => l x + r / (2 * ρ) * θ x - r / 4 * (1 - c x) ^ 2) (fun x hx => rises ρ0 (dl x hx) (dθ x hx) (dc x hx)) le_rfl (fun x hx _ => by
      refine mul_nonneg (by positivity) ?_
      have two : c x + c x ^ 2 ≤ 2 := by nlinarith [lo x hx, hi x hx]
      have := mul_le_mul_of_nonneg_left two (show 0 ≤ b * Real.exp (l x) by positivity)
      linarith [small x hx]) hs
  refine Real.exp_le_exp.2 (stays dl hm (fun x hx h => mul_nonneg r0 ?_) ht)
  have e := mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 h.le) a0
  by_contra! bad
  have h1 := mul_le_mul_of_nonneg_left (show θ x ≤ a * Real.exp m by linarith) k0
  have h2 : r / 4 * (1 - c 0) ^ 2 ≤ r / 4 * 1 := mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
  have h3 : 0 ≤ r / 4 * (1 - c x) ^ 2 := by positivity
  linarith [P x hx]

end AllThree
end Bamdp
#print axioms Bamdp.AllThree.true_gain
#print axioms Bamdp.AllThree.rises
#print axioms Bamdp.AllThree.kept_off
