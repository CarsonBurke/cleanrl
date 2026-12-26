import BamdpEnoughBits

/-!
# How many numbers a state needs when the moves aren't known

In short. `BamdpEnoughBits` and its reading did it for unknown pay and known moves. Here the world is the moves: `next place = A · phi (h, course so far, act) + normal noise`, `A` an unknown matrix, `d` by `k`, and `phi` any known features, bent as one likes. An episode has `H` acts.

1. **`d k + k (k + 1) / 2` whole numbers are enough** (`moves_enough`, `few_count`) for some write. The theorem says only that there is one; in the proof they are the sums of place times feature, and of feature times feature, scaled, rounded and cut off. The second table is shared by all `d` directions of the place, so nothing like `(d k)²` is held. Some agent on them loses at most `e` times the sum of what the best agent with the whole record loses in `N` episodes and `(4 H d + 1) P / N`; `P` is the most an episode pays. Any prior on bounded `A`.
2. **How large they are** (`size_le`): of the order of `N² · (d k + k²) · H · (r K · far + d (r K)²) / v`, with `far = k r K + √(6 v log N)`. So about `2 log₂ N` bits each, and logs of the rest.
3. **ANY set of ways, not only finitely many** (`ways_near`, `best_meas`). Nothing is asked of them but that they can be measured, together with the course (and that the space `E` of the start is countably generated): no topology, not compact, no continuity in the way, the course or the act. Countably many stand for all in the proof, since functions of the course with a mean are a separable space (`net`, `l1_sep`). How many isn't asked, as the state doesn't count them, and they enter no bound.
4. **Whoever goes by the one equation on these states is within a factor `3 e (1 + 2 (1 + log N))` of that same sum** (`moves_near`), by `EnoughBits.by_one`. At `N = 1000` the factor is about 137, and with `e³` about 1013. No agent loses more than `2 P N`, so for short lives this says nothing.
5. **Moves only nearly so** (`rough_enough`, `rough_near`): `next place = A · phi + off + noise`, `off` unknown and at most `ζ` in each direction. It may hang on the world, the way and the whole course in any manner. If `N H d ζ² (1 + 4 log N) ≤ v`, the same numbers do, with `e³` and `(4 H d + 5) P / N` in the places of `e` and the added part. So `ζ` may be of the order of `√(v / (N H d log N))`, which is small: `6.6e-5` widths at `N = 10⁴`, `H = 100`, `d = 6`. Here the ways are countably many.

## Why

* **The law of a course is built act by act** (`law`), and its odds against noise alone are a product over the acts (`law_density`). That the features hang on the course, and so on the noise before, doesn't matter: given the course they are known. In logs the odds are linear in `A` and in `Aᵀ A`, times the two tables (`odds_sums`).
* **The way comes in by its features only.** So one state serves all ways, and the pay is known from the way and the course.
* **What is off, over a life** (`toGo_off`, `ahead_off`). In the worst case the errors in the log odds add up over all acts, and `ζ` must be of the order of `1 / N`; that is by hand and less than what is shown. But in the mean over the noise they add up as a walk does. The odds of one law against the other, to a power, have a mean of at most `exp (power² · ζ² H d / 2 v)` an episode; so over `N` episodes the loss is off by one factor `e` in all, and by a chance of `N⁻²`. `BamdpEnoughBits` left open whether an error like `1 / √N` would do: here it does, but for the log.

## The body

* `Moves`: `key h (u, x)` is `phi (h, x, act)` at the act that `u` takes after the course `x`. `plain` is the case as one would write it: a fixed start, `phi`, a rule for the act, a pay by the course; the world is the matrix. The general one lets the start be drawn from a known law, which may hold draws of the agent's own, and lets the pay hang on the way too.
* A way is judged by the mean of its pay, against the best way of that world: the least upper bound, whether it is reached or not (`best`, `body`).
* Pay that isn't known: let it be one of the `d` directions, and `pay` read it off, cut off at `P`.

## Limits

* `A`, the features and the pay are bounded, and the bounds are in the size of the numbers. A normal prior must be cut off (`cut_off` in the reading does so for pay); not done here. Features of a place that isn't bounded must be cut off too: `phi (x) = x` as it stands isn't here.
* The noise is normal, of the same known variance `v > 0` in each direction, and the place is seen. Noise of another known shape: by hand, after a change of the axes, with the table then no longer always shared. Without noise, or with places not seen, nothing is said.
* The states are cut for `N`. One agent for all `N` isn't shown.
* In 5 the ways are countably many, as `off` may differ from way to way without limit. That `ζ` of a greater order than `1 / √N` fails isn't shown. By hand: such an error can be learned in `N` episodes, and these numbers don't hold it.
* No lower side: that fewer numbers fail isn't shown.
* The critic is a function of the law of world and state, as in `BamdpOneEquation`; how to find it, or the best way for a known `A`, isn't treated.

**Not new in kind**, from memory and not looked up: least squares and its two tables as what is enough for a linear model with normal noise, also when the inputs hang on the past; linear models of moves in known features (linear and "kernelised" control); change of measure for a course step by step (Girsanov, in steps); moments of the odds (Rényi). `claims_any`, `numbers_any`, `near_full`, `thin`, `through` and the lemmas on normal noise are after `BamdpEnoughBits` and `review/untilwrong/UntilWrongEnoughBits`, some word for word, since the reading isn't imported here.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace MovesBelief
open OneLineMemory OneEquation EnoughBits

/-! ## Countably many ways, in place of finitely many -/

lemma near_inf {U : Type*} [Nonempty U] (f : U → ℝ≥0∞) {ε : ℝ≥0∞} (ε0 : ε ≠ 0) : ∃ u, f u ≤ (⨅ u, f u) + ε := by
  rcases eq_or_ne (⨅ u, f u) ⊤ with t | t
  · exact ⟨Classical.arbitrary U, by rw [t]; simp⟩
  · obtain ⟨u, hu⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t ε0)
    exact ⟨u, hu.le⟩

section Claims
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}

/-- `EnoughBits.ahead_le`, for any ways. -/
lemma ahead_le_any {a c : ℝ≥0∞} (ha : a ≠ ⊤) (c0 : c ≠ 0) (hc : c ≠ ⊤) (n : ℕ) : ∀ {l l' : W → ℝ≥0∞}, (∀ w, a * l' w ≤ c * l w) → a * ahead B π ρ lik n l' ≤ c * ahead B π ρ lik n l := by
  induction n with
  | zero => intro l l' _; simp [ahead]
  | succ n ih =>
    intro l l' h
    rw [ahead, ahead]
    rw [ENNReal.mul_iInf_of_ne c0 hc]
    refine le_iInf fun u => (mul_le_mul_right (iInf_le _ u) a).trans ?_
    rw [mul_add, mul_add, ← lintegral_const_mul' _ _ ha, ← lintegral_const_mul' _ _ ha, ← lintegral_const_mul' _ _ hc, ← lintegral_const_mul' _ _ hc]
    refine add_le_add (lintegral_mono fun w => ?_) (lintegral_mono fun o => ih fun w => ?_)
    · calc _ = B.lack (w, u) * (a * l' w) := by ring
        _ ≤ B.lack (w, u) * (c * l w) := mul_le_mul_right (h w) _
        _ = _ := by ring
    · calc _ = a * l' w * lik (w, u, o) := by ring
        _ ≤ c * l w * lik (w, u, o) := mul_le_mul_left (h w) _
        _ = _ := by ring

variable [Countable U] [Nonempty U] [MeasurableSingletonClass U] [Countable S] [MeasurableSingletonClass S] [IsProbabilityMeasure π] [SFinite ρ]

/-- `EnoughBits.claims`, where the ways may be countably many: at each state one that comes within `η` of the best is taken. Beside `ahead`, the best by the record's odds. -/
theorem claims_any (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ) {s₀ : S}
    (l : ℕ → S → W → ℝ≥0∞) (ml : ∀ m s, Measurable (l m s)) (l0 : l 0 s₀ = fun _ => 1) (up : ℕ → S → U → O → S) (mup : ∀ m s u, Measurable (up m s u))
    (I : ℕ → S → Prop) (I0 : I 0 s₀) (bad : U → Set O) (mbad : ∀ u, MeasurableSet (bad u)) {β M c η : ℝ≥0∞} (η0 : η ≠ 0) (hβ : ∀ w u, B.see (w, u) (bad u) ≤ β) (hM : ∀ x, B.lack x ≤ M) (c1 : 1 ≤ c) (ct : c ≠ ⊤)
    (step : ∀ m < N, ∀ s u o, I m s → o ∉ bad u → I (m + 1) (up m s u o) ∧ ∃ a, a ≠ ⊤ ∧ (∀ w, l m s w * lik (w, u, o) ≤ a * l (m + 1) (up m s u o) w) ∧ ∀ w, a * l (m + 1) (up m s u o) w ≤ c * (l m s w * lik (w, u, o))) :
    ∃ act wr, loses B (blank π s₀) act wr N ≤ c ^ N * (ahead B π ρ lik N (fun _ => 1) + N * (N * (β * M) + η)) := by
  have pick : ∀ m s, ∃ u, ∫⁻ w, l m s w ∂π ≠ 0 → ∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ahead B π ρ lik (N - m - 1) (fun w => l m s w * lik (w, u, o)) ∂ρ ≤ ahead B π ρ lik (N - m - 1 + 1) (l m s) + η * ∫⁻ w, l m s w ∂π := fun m s => by
    by_cases h0 : ∫⁻ w, l m s w ∂π = 0
    · exact ⟨Classical.arbitrary U, fun h => absurd h0 h⟩
    · obtain ⟨u, hu⟩ := near_inf (fun u => ∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ahead B π ρ lik (N - m - 1) (fun w => l m s w * lik (w, u, o)) ∂ρ) (mul_ne_zero η0 h0)
      exact ⟨u, fun _ => hu⟩
  choose f hf using pick
  let act : ℕ → Rule S U := fun m => ⟨f m, measurable_of_countable _⟩
  let wr : ℕ → Rule (S × O) S := fun m => ⟨fun x => up m x.1 (f m x.1) x.2, measurable_from_prod_countable_right fun s => mup m s (f m s)⟩
  refine ⟨act, wr, ?_⟩
  have key : ∀ n m s, m + n = N → I m s → ∫⁻ w, toGo B act wr n m (w, s) * l m s w ∂π ≤ c ^ n * ahead B π ρ lik n (l m s) + c ^ n * (n * (N * (β * M) + η)) * ∫⁻ w, l m s w ∂π := fun n => by
    induction n with
    | zero => intro m s _ _; simp [toGo]
    | succ n ih =>
      intro m s hm hI
      obtain ⟨u, hu⟩ : ∃ u, u = f m s := ⟨_, rfl⟩
      by_cases h0 : ∫⁻ w, l m s w ∂π = 0
      · have z : ∀ᵐ w ∂π, l m s w = 0 := (lintegral_eq_zero_iff (ml m s)).1 h0
        have : ∫⁻ w, toGo B act wr (n + 1) m (w, s) * l m s w ∂π = 0 := by
          rw [← lintegral_zero (μ := π)]
          exact lintegral_congr_ae (z.mono fun w hw => by simp [hw])
        rw [this]; exact zero_le
      have hf' := hf m s h0
      rw [show N - m - 1 = n by omega, ← hu] at hf'
      have c0 : 1 ≤ c ^ (n + 1) := one_le_pow₀ c1
      have m1 : Measurable fun w => B.lack (w, u) * l m s w := (B.meas.comp (by fun_prop)).mul (ml m s)
      have mL : Measurable fun q : W × O => l m s q.1 * lik (q.1, u, q.2) := ((ml m s).comp measurable_fst).mul (hl.comp (by fun_prop))
      have mD : Measurable fun q : W × O => toGo B act wr n (m + 1) (q.1, up m s u q.2) := (toGo_meas n _).comp (measurable_fst.prodMk ((mup m s u).comp measurable_snd))
      have mk : ∀ w, Measurable fun o => lik (w, u, o) := fun w => hl.comp (by fun_prop)
      have mass : ∫⁻ o, ∫⁻ w, l m s w * lik (w, u, o) ∂π ∂ρ = ∫⁻ w, l m s w ∂π := by
        rw [lintegral_lintegral_swap (f := fun o w => l m s w * lik (w, u, o)) (mL.comp measurable_swap).aemeasurable]
        refine lintegral_congr fun w => ?_
        rw [lintegral_const_mul _ (mk w)]
        have := measure_univ (μ := B.see (w, u))
        rw [hs, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at this
        rw [this, mul_one]
      have lost : ∫⁻ o, (bad u).indicator (fun o => ∫⁻ w, l m s w * lik (w, u, o) ∂π) o ∂ρ ≤ β * ∫⁻ w, l m s w ∂π := by
        rw [lintegral_indicator (mbad u), lintegral_lintegral_swap (f := fun o w => l m s w * lik (w, u, o)) (mL.comp measurable_swap).aemeasurable, ← lintegral_const_mul _ (ml m s)]
        refine lintegral_mono fun w => ?_
        rw [lintegral_const_mul _ (mk w)]
        have := hβ w u
        rw [hs, withDensity_apply _ (mbad u)] at this
        rw [mul_comm]; exact mul_le_mul_left this _
      have e : ∫⁻ w, toGo B act wr (n + 1) m (w, s) * l m s w ∂π = ∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ∫⁻ w, toGo B act wr n (m + 1) (w, up m s u o) * (l m s w * lik (w, u, o)) ∂π ∂ρ := by
        rw [lintegral_lintegral_swap (f := fun o w => toGo B act wr n (m + 1) (w, up m s u o) * (l m s w * lik (w, u, o))) ((mD.mul mL).comp measurable_swap).aemeasurable, ← lintegral_add_left m1]
        refine lintegral_congr fun w => ?_
        have m2 : Measurable fun o => toGo B act wr n (m + 1) (w, up m s u o) := mD.comp measurable_prodMk_left
        have : toGo B act wr (n + 1) m (w, s) = B.lack (w, u) + ∫⁻ o, lik (w, u, o) * toGo B act wr n (m + 1) (w, up m s u o) ∂ρ := by
          rw [toGo]
          change B.lack (w, f m s) + ∫⁻ o, toGo B act wr n (m + 1) (w, up m s (f m s) o) ∂B.see (w, f m s) = _
          rw [← hu, hs, lintegral_withDensity_eq_lintegral_mul _ (mk w) m2]; rfl
        have m5 : Measurable fun o => lik (w, u, o) * toGo B act wr n (m + 1) (w, up m s u o) := (mk w).mul m2
        rw [this, add_mul, ← lintegral_mul_const _ m5]
        congr 1
        exact lintegral_congr fun o => by ring
      have each : ∀ o, ∫⁻ w, toGo B act wr n (m + 1) (w, up m s u o) * (l m s w * lik (w, u, o)) ∂π ≤
          c ^ (n + 1) * ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) + c ^ (n + 1) * (n * (N * (β * M) + η)) * ∫⁻ w, l m s w * lik (w, u, o) ∂π + n * M * (bad u).indicator (fun o => ∫⁻ w, l m s w * lik (w, u, o) ∂π) o := fun o => by
        by_cases ho : o ∈ bad u
        · have m5 : Measurable fun w => l m s w * lik (w, u, o) := mL.comp measurable_prodMk_right
          rw [Set.indicator_of_mem ho]
          exact ((lintegral_mono fun w => mul_le_mul_left (toGo_le hM n _ _) _).trans (lintegral_const_mul _ m5).le).trans le_add_self
        · obtain ⟨hI', a, ha, h1, h2⟩ := step m (by omega) s u o hI ho
          refine le_trans ?_ le_self_add
          have mt : Measurable fun w => toGo B act wr n (m + 1) (w, up m s u o) := mD.comp measurable_prodMk_right
          calc _ ≤ ∫⁻ w, a * (toGo B act wr n (m + 1) (w, up m s u o) * l (m + 1) (up m s u o) w) ∂π := lintegral_mono fun w => by
                calc _ ≤ toGo B act wr n (m + 1) (w, up m s u o) * (a * l (m + 1) (up m s u o) w) := mul_le_mul_right (h1 w) _
                  _ = _ := by ring
            _ = a * ∫⁻ w, toGo B act wr n (m + 1) (w, up m s u o) * l (m + 1) (up m s u o) w ∂π := lintegral_const_mul _ (mt.mul (ml _ _))
            _ ≤ a * (c ^ n * ahead B π ρ lik n (l (m + 1) (up m s u o)) + c ^ n * (n * (N * (β * M) + η)) * ∫⁻ w, l (m + 1) (up m s u o) w ∂π) := mul_le_mul_right (ih (m + 1) _ (by omega) hI') _
            _ = c ^ n * (a * ahead B π ρ lik n (l (m + 1) (up m s u o))) + c ^ n * (n * (N * (β * M) + η)) * (a * ∫⁻ w, l (m + 1) (up m s u o) w ∂π) := by ring
            _ ≤ c ^ n * (c * ahead B π ρ lik n (fun w => l m s w * lik (w, u, o))) + c ^ n * (n * (N * (β * M) + η)) * (c * ∫⁻ w, l m s w * lik (w, u, o) ∂π) := by
                refine add_le_add (mul_le_mul_right (ahead_le_any ha (zero_lt_one.trans_le c1).ne' ct n h2) _) (mul_le_mul_right ?_ _)
                rw [← lintegral_const_mul' _ _ ha, ← lintegral_const_mul' _ _ ct]; exact lintegral_mono h2
            _ = _ := by ring
      have mA : Measurable fun o => ahead B π ρ lik n fun w => l m s w * lik (w, u, o) := ahead_meas hl n mL
      have mm : Measurable fun o => ∫⁻ w, l m s w * lik (w, u, o) ∂π := mL.lintegral_prod_left'
      rw [e]
      refine (add_le_add le_rfl (lintegral_mono each)).trans ?_
      have m6 : Measurable fun o => c ^ (n + 1) * ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) + c ^ (n + 1) * (n * (N * (β * M) + η)) * ∫⁻ w, l m s w * lik (w, u, o) ∂π := (mA.const_mul _).add (mm.const_mul _)
      rw [lintegral_add_left m6, lintegral_add_left (mA.const_mul _), lintegral_const_mul _ mA, lintegral_const_mul _ mm, lintegral_const_mul _ (mm.indicator (mbad u)), mass]
      calc _ ≤ c ^ (n + 1) * ∫⁻ w, B.lack (w, u) * l m s w ∂π + (c ^ (n + 1) * ∫⁻ o, ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) ∂ρ + c ^ (n + 1) * (n * (N * (β * M) + η)) * ∫⁻ w, l m s w ∂π + c ^ (n + 1) * (N * M * (β * ∫⁻ w, l m s w ∂π))) := by
            refine add_le_add (le_mul_of_one_le_left' c0) (add_le_add le_rfl ((mul_le_mul' (mul_le_mul_left (by exact_mod_cast (by omega : n ≤ N)) _) lost).trans (le_mul_of_one_le_left' c0)))
        _ = c ^ (n + 1) * (∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) ∂ρ) + c ^ (n + 1) * (n * (N * (β * M) + η) + N * (β * M)) * ∫⁻ w, l m s w ∂π := by ring
        _ ≤ c ^ (n + 1) * (ahead B π ρ lik (n + 1) (l m s) + η * ∫⁻ w, l m s w ∂π) + c ^ (n + 1) * (n * (N * (β * M) + η) + N * (β * M)) * ∫⁻ w, l m s w ∂π := add_le_add (mul_le_mul_right hf' _) le_rfl
        _ = _ := by push_cast; ring
  have h := key N 0 s₀ (zero_add N) I0
  simp only [l0, mul_one, lintegral_const, measure_univ] at h
  rw [loses_toGo]
  exact h.trans (mul_add _ _ _).ge

end Claims

section Numbers
variable {W U : Type*} {O ι : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [Fintype ι]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}
variable [Countable U] [Nonempty U] [MeasurableSingletonClass U] [IsProbabilityMeasure π] [SFinite ρ]

/-- `Checks.numbers_own` of the reading `UntilWrongEnoughBits`, for countably many ways: the odds are made of finitely many sums, and the sums are held on a grid. -/
theorem numbers_any (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ)
    {φ : ι → W → ℝ} (mφ : ∀ i, Measurable (φ i)) (φ1 : ∀ i w, |φ i w| ≤ 1) {T : ι → U → O → ℝ} (mT : ∀ i u, Measurable (T i u)) {g : U → O → ℝ≥0∞} (gt : ∀ u o, g u o ≠ ⊤)
    (hlik : ∀ w u o, lik (w, u, o) = g u o * ENNReal.ofReal (Real.exp (∑ i, φ i w * T i u o)))
    (bad : U → Set O) (mbad : ∀ u, MeasurableSet (bad u)) {β M η : ℝ≥0∞} (η0 : η ≠ 0) (hβ : ∀ w u, B.see (w, u) (bad u) ≤ β) (hM : ∀ x, B.lack x ≤ M)
    {R δ : ℝ} (δ0 : 0 < δ) (hT : ∀ i u o, o ∉ bad u → |T i u o| ≤ R) {q : ℕ} (hq : R / δ + 1 ≤ q) :
    ∃ act wr, loses B (blank π (zero (N * q) : ι → Grid (N * q))) act wr N ≤ ENNReal.ofReal (Real.exp (N * (Fintype.card ι * δ))) * (ahead B π ρ lik N (fun _ => 1) + N * (N * (β * M) + η)) := by
  set p : ℝ := (Fintype.card ι : ℝ) with hp
  have Z0 : (-((N * q : ℕ) : ℤ)) ≤ (N * q : ℕ) := by have : (0 : ℤ) ≤ (N * q : ℕ) := Int.natCast_nonneg _
                                                     omega
  let l : ℕ → (ι → Grid (N * q)) → W → ℝ≥0∞ := fun _ s w => ENNReal.ofReal (Real.exp (∑ i, φ i w * (δ * (s i : ℤ))))
  let up : ℕ → (ι → Grid (N * q)) → U → O → (ι → Grid (N * q)) := fun _ s u o i => Set.projIcc _ _ Z0 ((s i : ℤ) + round (T i u o / δ))
  have c1 : 1 ≤ ENNReal.ofReal (Real.exp (p * δ)) := by
    rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by positivity))
  obtain ⟨act, wr, h⟩ := claims_any (B := B) (π := π) hl hs N (s₀ := (zero (N * q) : ι → Grid (N * q))) l (fun _ s => by
      have : Measurable fun w => ∑ i, φ i w * (δ * (s i : ℤ)) := Finset.measurable_sum _ fun i _ => (mφ i).mul_const _
      exact (Real.measurable_exp.comp this).ennreal_ofReal) (by funext w; simp [l, zero]) up (fun _ s u => Measurable.of_eval fun i => by
      have h1 : Measurable fun o => round (T i u o / δ) := by
        have : (fun o => round (T i u o / δ)) = fun o => ⌊T i u o / δ + 1 / 2⌋ := by funext o; exact round_eq _
        rw [this]; exact floor_meas.comp (((mT i u).div_const δ).add_const _)
      exact (Measurable.of_discrete (f := fun k : ℤ => Set.projIcc _ _ Z0 ((s i : ℤ) + k))).comp h1)
    (fun m s => ∀ i, |(s i : ℤ)| ≤ m * q) (by simp [zero]) bad mbad η0 hβ hM c1 ENNReal.ofReal_ne_top (by
      intro m hm s u o hI ho
      have r1 : ∀ i, |round (T i u o / δ)| ≤ (q : ℤ) := fun i => by
        have a1 := abs_sub_round (T i u o / δ)
        have a2 : |T i u o / δ| ≤ R / δ := by rw [abs_div, abs_of_pos δ0]; exact div_le_div_of_nonneg_right (hT i u o ho) δ0.le
        have a3 : |(round (T i u o / δ) : ℝ)| ≤ q := by
          rw [abs_le] at *; constructor <;> linarith [a1.1, a1.2, a2.1, a2.2]
        exact_mod_cast a3
      have s1 : ∀ i, |(s i : ℤ) + round (T i u o / δ)| ≤ (m + 1 : ℕ) * q := fun i => by
        refine (abs_add_le _ _).trans ((add_le_add (hI i) (r1 i)).trans (le_of_eq ?_)); push_cast; ring
      have s2 : ∀ i, ((up m s u o i : Grid (N * q)) : ℤ) = (s i : ℤ) + round (T i u o / δ) := fun i => by
        have : ((m + 1 : ℕ) : ℤ) * q ≤ (N * q : ℕ) := by exact_mod_cast Nat.mul_le_mul_right q hm
        have h3 := abs_le.1 ((s1 i).trans this)
        exact congrArg Subtype.val (Set.projIcc_of_mem Z0 h3)
      have near : ∀ w, |∑ i, φ i w * (δ * (up m s u o i : ℤ)) - (∑ i, φ i w * (δ * (s i : ℤ)) + ∑ i, φ i w * T i u o)| ≤ p * (δ / 2) := fun w => by
        rw [← sum_add_distrib, ← sum_sub_distrib]
        refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (δ / 2) fun i _ => ?_).trans (by rw [nsmul_eq_mul]; rfl))
        rw [s2 i]
        have e1 : φ i w * (δ * (((s i : ℤ) + round (T i u o / δ) : ℤ) : ℝ)) - (φ i w * (δ * (s i : ℤ)) + φ i w * T i u o) = φ i w * (δ * (round (T i u o / δ) - T i u o / δ)) := by
          push_cast; field_simp; ring
        rw [e1, abs_mul, abs_mul, abs_of_pos δ0, abs_sub_comm]
        calc _ ≤ 1 * (δ * (1 / 2)) := by gcongr; exacts [φ1 i w, abs_sub_round _]
          _ = _ := by ring
      refine ⟨fun i => by rw [s2 i]; exact s1 i, g u o * ENNReal.ofReal (Real.exp (p * (δ / 2))), ENNReal.mul_ne_top (gt u o) ENNReal.ofReal_ne_top, fun w => ?_, fun w => ?_⟩
      · rw [hlik]; simp only [l]
        rw [mul_left_comm, mul_assoc]
        refine mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).1
        linarith
      · rw [hlik]; simp only [l]
        rw [mul_left_comm _ (g u o), mul_left_comm _ (g u o), mul_assoc]
        refine mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).2
        linarith)
  refine ⟨act, wr, h.trans (le_of_eq ?_)⟩
  rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_natCast_mul]
end Numbers
/-! ## A body beside another with fewer ways -/

section Beside
universe v
variable {W U D : Type*} {O H S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace D] [MeasurableSpace O] [MeasurableSpace H] [MeasurableSpace S]
variable {B : Body W U O} {B' : Body W D O} {d d₁ ε M : ℝ≥0∞} {near : U → D}

/-- The law `μ'` puts no more on anything than `μ` does, and `d`. -/
def Near (d : ℝ≥0∞) (μ μ' : Measure (W × H)) : Prop :=
  ∀ F : W × H → ℝ≥0∞, Measurable F → ∀ K, (∀ x, F x ≤ K) → ∫⁻ x, F x ∂μ' ≤ ∫⁻ x, F x ∂μ + K * d

variable (mn : Measurable near) (hl : ∀ w u, B'.lack (w, near u) ≤ B.lack (w, u) + ε)
  (hs : ∀ w u, ∀ F : O → ℝ≥0∞, Measurable F → ∀ K, (∀ o, F o ≤ K) → ∫⁻ o, F o ∂B'.see (w, near u) ≤ ∫⁻ o, F o ∂B.see (w, u) + K * d₁)

include hs in
lemma near_told {μ μ' : Measure (W × H)} [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'] (h : Near d μ μ') (u : Rule H U) :
    Near (d + d₁) (told B μ u) (told B' μ' ⟨near ∘ u.1, mn.comp u.2⟩) := by
  intro F hF K hK
  rw [lint_told _ _ hF, lint_told _ _ hF]
  have mG : Measurable fun x : W × H => ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) :=
    Measurable.lintegral_kernel_prod_right' (κ := B.see.comap _ (way_meas u)) (f := fun q : (W × H) × O => F (q.1.1, (q.1.2, q.2))) (by fun_prop)
  calc _ ≤ ∫⁻ x, (∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) + K * d₁) ∂μ' := lintegral_mono fun x => hs _ _ _ (hF.comp (by fun_prop)) K fun o => hK _
    _ = ∫⁻ x, ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) ∂μ' + K * d₁ := by
        rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
    _ ≤ ∫⁻ x, ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) ∂μ + K * d + K * d₁ := by
        gcongr
        exact h _ mG K fun x => (lintegral_mono fun o => hK _).trans (by rw [lintegral_const, measure_univ, mul_one])
    _ = _ := by ring

include hl hs mn in
/-- **Whoever has the whole record of the body with all ways is copied in the body with fewer**: it lives the near way and takes what it is shown for what the other would have been shown. After `Checks.near_full` in the reading `UntilWrongEnoughBits`. -/
theorem near_full (hM : ∀ x, B.lack x ≤ M) (n : ℕ) : ∀ {H : Type v} [MeasurableSpace H] {d : ℝ≥0∞} (μ μ' : Measure (W × H)) [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'], Near d μ μ' →
    full B' n μ' ≤ full B n μ + n * (M * (d + n * d₁) + ε) := by
  induction n with
  | zero => intro H _ d μ μ' _ _ _; simp [full]
  | succ n ih =>
    intro H _ d μ μ' _ _ h
    rw [full, full, ENNReal.iInf_add]
    refine le_iInf fun u => (iInf_le _ ⟨near ∘ u.1, mn.comp u.2⟩).trans ?_
    have m1 : Measurable fun x : W × H => B.lack (x.1, u.1 x.2) := B.meas.comp (way_meas u)
    have a : lacks B' μ' ⟨near ∘ u.1, mn.comp u.2⟩ ≤ lacks B μ u + (M * d + ε) := by
      calc _ ≤ ∫⁻ x, (B.lack (x.1, u.1 x.2) + ε) ∂μ' := lintegral_mono fun x => hl _ _
        _ = ∫⁻ x, B.lack (x.1, u.1 x.2) ∂μ' + ε := by rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
        _ ≤ lacks B μ u + M * d + ε := by gcongr; exact h _ m1 M fun x => hM _
        _ = _ := add_assoc _ _ _
    refine (add_le_add a (ih _ _ (near_told mn hs h u))).trans ?_
    calc _ = lacks B μ u + full B n (told B μ u) + (M * d + ε + n * (M * (d + (n + 1) * d₁) + ε)) := by ring
      _ ≤ lacks B μ u + full B n (told B μ u) + (M * (d + (n + 1) * d₁) + ε + n * (M * (d + (n + 1) * d₁) + ε)) := by gcongr; exact le_self_add
      _ = _ := by push_cast; ring

/-- The same body, with only the ways `way x`. -/
noncomputable def thin (B : Body W U O) {way : D → U} (mw : Measurable way) : Body W D O where
  lack x := B.lack (x.1, way x.2)
  meas := B.meas.comp (by fun_prop)
  see := B.see.comap (fun x => (x.1, way x.2)) (by fun_prop)
  one := inferInstance

/-- An agent for the body with fewer ways, in the body with all. -/
def through {way : D → U} (mw : Measurable way) (act : ℕ → Rule S D) : ℕ → Rule S U := fun m => ⟨way ∘ (act m).1, mw.comp (act m).2⟩

lemma loses_through {way : D → U} (mw : Measurable way) {π : Measure W} [IsProbabilityMeasure π] (s₀ : S) (act : ℕ → Rule S D) (wr : ℕ → Rule (S × O) S) (N : ℕ) :
    loses B (blank π s₀) (through mw act) wr N = loses (thin B mw) (blank π s₀) act wr N := by
  have same : ∀ n m x, toGo B (through mw act) wr n m x = toGo (thin B mw) act wr n m x := fun n => by
    induction n with
    | zero => intro m x; rfl
    | succ n ih => intro m x; rw [toGo, toGo]; simp only [ih]; rfl
  rw [loses_toGo, loses_toGo]
  exact lintegral_congr fun w => same _ _ _
end Beside

/-! ## A body beside another whose answers are a little off -/

section Off
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable {B B' : Body W U O} {π : Measure W} {ρ : Measure O} {e e' : W × U × O → ℝ}

/-- `exp`, as a chance is counted. -/
noncomputable def ex (x : ℝ) : ℝ≥0∞ := ENNReal.ofReal (Real.exp x)
lemma ex_add (x y : ℝ) : ex (x + y) = ex x * ex y := by rw [ex, Real.exp_add, ENNReal.ofReal_mul (Real.exp_nonneg _)]; rfl
lemma ex_zero : ex 0 = 1 := by simp [ex]
lemma ex_top (x : ℝ) : ex x ≠ ⊤ := ENNReal.ofReal_ne_top
lemma ex_pos (x : ℝ) : ex x ≠ 0 := by simp [ex, Real.exp_pos]
lemma ex_le {x y : ℝ} (h : x ≤ y) : ex x ≤ ex y := ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 h)
lemma ex_one {x : ℝ} (h : 0 ≤ x) : 1 ≤ ex x := ex_zero ▸ ex_le h
lemma ex_pow (x : ℝ) (n : ℕ) : ex x ^ n = ex (n * x) := by rw [ex, ex, ← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_natCast_mul]
@[fun_prop] lemma ex_meas : Measurable ex := Real.measurable_exp.ennreal_ofReal

variable (me : Measurable e) (me' : Measurable e') (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => ex (e (w, u, o))) (hs' : ∀ w u, B'.see (w, u) = ρ.withDensity fun o => ex (e' (w, u, o)))
  {M g : ℝ≥0∞} (hM : ∀ x, B.lack x ≤ M) {lam : ℝ} (l0 : 0 ≤ lam) (g1 : 1 ≤ g)

include me me' hs hs' hM l0 g1 in
/-- **The loss under one law of the answers beside that under another, over many episodes.** `B` and `B'` differ only in the chances of what is shown. Let the odds of the one against the other, to the power `lam`, have a mean of at most `g` in an episode. Then in `n` episodes the loss is off by a factor `exp t`, and by `n M exp (- lam t) g ^ n`. The factor is paid once for all episodes, and not in each. -/
lemma toGo_off (hB : ∀ x, B'.lack x = B.lack x) (hg : ∀ w u, ∫⁻ o, ex (lam * (e (w, u, o) - e' (w, u, o)) + e (w, u, o)) ∂ρ ≤ g) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (n : ℕ) :
    ∀ m x t, toGo B act wr n m x ≤ ex t * toGo B' act wr n m x + n * M * (ex (-(lam * t)) * g ^ n) := by
  induction n with
  | zero => intro m x t; simp [toGo]
  | succ n ih =>
    intro m x t
    obtain ⟨w, s⟩ := x
    set u := (act m).1 s with hu
    have mk : Measurable fun o => e (w, u, o) := me.comp (by fun_prop)
    have mk' : Measurable fun o => e' (w, u, o) := me'.comp (by fun_prop)
    have mx : Measurable fun o => ex (e (w, u, o)) := ex_meas.comp mk
    have mx' : Measurable fun o => ex (e' (w, u, o)) := ex_meas.comp mk'
    have mw : Measurable fun o : O => (w, (wr m).1 (s, o)) := measurable_const.prodMk ((wr m).2.comp (by fun_prop))
    have m2 : Measurable fun o => toGo B act wr n (m + 1) (w, (wr m).1 (s, o)) := (toGo_meas n _).comp mw
    have m2' : Measurable fun o => toGo B' act wr n (m + 1) (w, (wr m).1 (s, o)) := (toGo_meas n _).comp mw
    have first : B.lack (w, u) ≤ ex t * B.lack (w, u) + M * (ex (-(lam * t)) * g ^ (n + 1)) := by
      rcases le_total 0 t with h | h
      · exact (le_mul_of_one_le_left' (ex_one h)).trans le_self_add
      · refine (hM _).trans (le_trans ?_ le_add_self)
        exact le_mul_of_one_le_right' (one_le_mul (ex_one (by nlinarith)) (one_le_pow₀ g1))
    have later : ∫⁻ o, toGo B act wr n (m + 1) (w, (wr m).1 (s, o)) ∂B.see (w, u) ≤ ex t * ∫⁻ o, toGo B' act wr n (m + 1) (w, (wr m).1 (s, o)) ∂B'.see (w, u) + n * M * (ex (-(lam * t)) * g ^ (n + 1)) := by
      rw [hs, hs', lintegral_withDensity_eq_lintegral_mul _ mx m2, lintegral_withDensity_eq_lintegral_mul _ mx' m2']
      have m3 : Measurable fun o => ex t * (ex (e' (w, u, o)) * toGo B' act wr n (m + 1) (w, (wr m).1 (s, o))) := (mx'.mul m2').const_mul _
      have m4 : Measurable fun o => ex (lam * (e (w, u, o) - e' (w, u, o)) + e (w, u, o)) := by fun_prop
      calc _ ≤ ∫⁻ o, (ex t * (ex (e' (w, u, o)) * toGo B' act wr n (m + 1) (w, (wr m).1 (s, o))) + n * M * (ex (-(lam * t)) * g ^ n) * ex (lam * (e (w, u, o) - e' (w, u, o)) + e (w, u, o))) ∂ρ := lintegral_mono fun o => by
            have h := mul_le_mul_right (ih (m + 1) (w, (wr m).1 (s, o)) (t - (e (w, u, o) - e' (w, u, o)))) (ex (e (w, u, o)))
            refine h.trans (le_of_eq ?_)
            rw [mul_add]
            congr 1
            · rw [← mul_assoc, ← mul_assoc, ← ex_add, ← ex_add]; congr 2; ring
            · rw [show -(lam * (t - (e (w, u, o) - e' (w, u, o)))) = -(lam * t) + lam * (e (w, u, o) - e' (w, u, o)) by ring, ex_add, ex_add]; ring
        _ = ex t * ∫⁻ o, ex (e' (w, u, o)) * toGo B' act wr n (m + 1) (w, (wr m).1 (s, o)) ∂ρ + n * M * (ex (-(lam * t)) * g ^ n) * ∫⁻ o, ex (lam * (e (w, u, o) - e' (w, u, o)) + e (w, u, o)) ∂ρ := by
            rw [lintegral_add_left m3, lintegral_const_mul' _ _ (ex_top t), lintegral_const_mul _ m4]
        _ ≤ _ := by
            refine add_le_add le_rfl ((mul_le_mul_right (hg w u) _).trans (le_of_eq ?_))
            rw [pow_succ]; ring
    calc _ ≤ (ex t * B.lack (w, u) + M * (ex (-(lam * t)) * g ^ (n + 1))) + (ex t * ∫⁻ o, toGo B' act wr n (m + 1) (w, (wr m).1 (s, o)) ∂B'.see (w, u) + n * M * (ex (-(lam * t)) * g ^ (n + 1))) := add_le_add first later
      _ = ex t * (B.lack (w, u) + ∫⁻ o, toGo B' act wr n (m + 1) (w, (wr m).1 (s, o)) ∂B'.see (w, u)) + (n + 1 : ℕ) * M * (ex (-(lam * t)) * g ^ (n + 1)) := by push_cast; ring
      _ = _ := by rw [← hB]; rfl

variable [IsProbabilityMeasure π] [SFinite ρ]
include me me' hM l0 g1 in
/-- The same for the best by the record's odds, the other way about. `f`, `f'`: what the record so far says of the worlds under either law. -/
lemma ahead_off (hB : ∀ x, B'.lack x = B.lack x) (hg : ∀ w u, ∫⁻ o, ex (lam * (e' (w, u, o) - e (w, u, o)) + e' (w, u, o)) ∂ρ ≤ g) (t : ℝ) (n : ℕ) :
    ∀ {f f' : W → ℝ}, Measurable f → Measurable f' → ahead B' π ρ (fun q => ex (e' q)) n (fun w => ex (f' w)) ≤ ex t * ahead B π ρ (fun q => ex (e q)) n (fun w => ex (f w)) + n * M * (ex (-(lam * t)) * g ^ n) * ∫⁻ w, ex (lam * (f' w - f w) + f' w) ∂π := by
  induction n with
  | zero => intro f f' _ _; simp [ahead]
  | succ n ih =>
    intro f f' mf mf'
    rw [ahead, ahead, ENNReal.mul_iInf_of_ne (ex_pos t) (ex_top t), ENNReal.iInf_add]
    refine iInf_mono fun u => ?_
    set I := ∫⁻ w, ex (lam * (f' w - f w) + f' w) ∂π with hI
    have m1 : Measurable fun w => B.lack (w, u) * ex (f w) := (B.meas.comp (by fun_prop)).mul (by fun_prop)
    have m0 : Measurable fun w => ex (lam * (f' w - f w) + f' w) := by fun_prop
    have first : ∫⁻ w, B'.lack (w, u) * ex (f' w) ∂π ≤ ex t * ∫⁻ w, B.lack (w, u) * ex (f w) ∂π + M * (ex (-(lam * t)) * g ^ (n + 1)) * I := by
      rw [← lintegral_const_mul _ m1, ← lintegral_const_mul _ m0, ← lintegral_add_left (m1.const_mul _)]
      refine lintegral_mono fun w => ?_
      rw [hB]
      rcases le_total (f' w) (t + f w) with h | h
      · refine le_trans ?_ le_self_add
        calc _ ≤ B.lack (w, u) * ex (t + f w) := mul_le_mul_right (ex_le h) _
          _ = _ := by rw [ex_add]; ring
      · refine le_trans ?_ le_add_self
        calc _ ≤ M * ex (-(lam * t) + (lam * (f' w - f w) + f' w)) := mul_le_mul' (hM _) (ex_le (by nlinarith))
          _ = M * (ex (-(lam * t)) * 1) * ex (lam * (f' w - f w) + f' w) := by rw [ex_add]; ring
          _ ≤ _ := by gcongr; exact one_le_pow₀ g1
    have mE : Measurable fun q : W × O => e (q.1, u, q.2) := me.comp (by fun_prop)
    have mE' : Measurable fun q : W × O => e' (q.1, u, q.2) := me'.comp (by fun_prop)
    have mJ : Measurable fun q : W × O => ex (lam * ((f' q.1 + e' (q.1, u, q.2)) - (f q.1 + e (q.1, u, q.2))) + (f' q.1 + e' (q.1, u, q.2))) := by fun_prop
    have later : ∫⁻ o, ahead B' π ρ (fun q => ex (e' q)) n (fun w => ex (f' w) * ex (e' (w, u, o))) ∂ρ ≤ ex t * ∫⁻ o, ahead B π ρ (fun q => ex (e q)) n (fun w => ex (f w) * ex (e (w, u, o))) ∂ρ + n * M * (ex (-(lam * t)) * g ^ (n + 1)) * I := by
      have swap : ∫⁻ o, ∫⁻ w, ex (lam * ((f' w + e' (w, u, o)) - (f w + e (w, u, o))) + (f' w + e' (w, u, o))) ∂π ∂ρ ≤ g * I := by
        rw [lintegral_lintegral_swap (f := fun o w => ex (lam * ((f' w + e' (w, u, o)) - (f w + e (w, u, o))) + (f' w + e' (w, u, o)))) (mJ.comp measurable_swap).aemeasurable, hI, ← lintegral_const_mul _ m0]
        refine lintegral_mono fun w => ?_
        have m5 : Measurable fun o => ex (lam * (e' (w, u, o) - e (w, u, o)) + e' (w, u, o)) := by
          have h1 : Measurable fun o => e (w, u, o) := mE.comp measurable_prodMk_left
          have h2 : Measurable fun o => e' (w, u, o) := mE'.comp measurable_prodMk_left
          fun_prop
        calc _ = ∫⁻ o, ex (lam * (f' w - f w) + f' w) * ex (lam * (e' (w, u, o) - e (w, u, o)) + e' (w, u, o)) ∂ρ := lintegral_congr fun o => by rw [← ex_add]; congr 1; ring
          _ = ex (lam * (f' w - f w) + f' w) * ∫⁻ o, ex (lam * (e' (w, u, o) - e (w, u, o)) + e' (w, u, o)) ∂ρ := lintegral_const_mul _ m5
          _ ≤ _ := by rw [mul_comm g]; exact mul_le_mul_right (hg w u) _
      calc _ ≤ ∫⁻ o, (ex t * ahead B π ρ (fun q => ex (e q)) n (fun w => ex (f w) * ex (e (w, u, o))) + n * M * (ex (-(lam * t)) * g ^ n) * ∫⁻ w, ex (lam * ((f' w + e' (w, u, o)) - (f w + e (w, u, o))) + (f' w + e' (w, u, o))) ∂π) ∂ρ := lintegral_mono fun o => by
            simp only [← ex_add]
            exact ih (mf.add (mE.comp measurable_prodMk_right)) (mf'.add (mE'.comp measurable_prodMk_right))
        _ = ex t * ∫⁻ o, ahead B π ρ (fun q => ex (e q)) n (fun w => ex (f w) * ex (e (w, u, o))) ∂ρ + n * M * (ex (-(lam * t)) * g ^ n) * ∫⁻ o, ∫⁻ w, ex (lam * ((f' w + e' (w, u, o)) - (f w + e (w, u, o))) + (f' w + e' (w, u, o))) ∂π ∂ρ := by
            rw [lintegral_add_right _ (mJ.lintegral_prod_left'.const_mul _), lintegral_const_mul' _ _ (ex_top t), lintegral_const_mul _ mJ.lintegral_prod_left']
        _ ≤ _ := by
            refine add_le_add le_rfl ((mul_le_mul_right swap _).trans (le_of_eq ?_))
            rw [pow_succ]; ring
    calc _ ≤ _ := add_le_add first later
      _ = _ := by push_cast; ring
end Off

/-! ## Answers with normal noise, several in an episode -/

section Noise
variable {v : ℝ≥0}

lemma density (hv : v ≠ 0) (m : ℝ) : gaussianReal m v = (gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp ((m * y - m ^ 2 / 2) / v)) := by
  have v0 : (v : ℝ) ≠ 0 := by exact_mod_cast hv
  rw [gaussianReal_of_var_ne_zero _ hv, gaussianReal_of_var_ne_zero _ hv, ← withDensity_mul _ (measurable_gaussianPDF _ _) (by fun_prop)]
  congr 1
  funext y
  simp only [Pi.mul_apply, gaussianPDF, gaussianPDFReal]
  rw [← ENNReal.ofReal_mul (by positivity), mul_assoc (√_)⁻¹ (Real.exp _) (Real.exp _), ← Real.exp_add]
  congr 3
  field_simp; ring

lemma pi_density {L : ℕ} (ρ : Measure ℝ) [IsProbabilityMeasure ρ] {f : Fin L → ℝ → ℝ≥0∞} (mf : ∀ l, Measurable (f l)) [∀ l, IsProbabilityMeasure (ρ.withDensity (f l))] :
    Measure.pi (fun l => ρ.withDensity (f l)) = (Measure.pi fun _ : Fin L => ρ).withDensity fun y => ∏ l, f l (y l) := by
  refine Measure.pi_eq fun s hs => ?_
  have f0 : ∀ l, Measurable ((s l).indicator (f l)) := fun l => (mf l).indicator (hs l)
  have ms : MeasurableSet (Set.univ.pi s) := MeasurableSet.univ_pi hs
  have e : (Set.univ.pi s).indicator (fun y : Fin L → ℝ => ∏ l, f l (y l)) = fun y => ∏ l, (s l).indicator (f l) (y l) := by
    funext y
    by_cases h : y ∈ Set.univ.pi s
    · rw [Set.indicator_of_mem h]
      exact prod_congr rfl fun l _ => (Set.indicator_of_mem (h l trivial) (f := f l)).symm
    · rw [Set.indicator_of_notMem h]
      obtain ⟨l, hl⟩ : ∃ l, y l ∉ s l := by simpa [Set.mem_pi] using h
      exact (prod_eq_zero (mem_univ l) (Set.indicator_of_notMem hl _)).symm
  have ind : iIndepFun (fun (l : Fin L) (y : Fin L → ℝ) => (s l).indicator (f l) (y l)) (Measure.pi fun _ : Fin L => ρ) := iIndepFun_pi fun l => (f0 l).aemeasurable
  have h := lintegral_prod_eq_prod_lintegral_of_indepFun univ _ ind fun l => (f0 l).comp (measurable_pi_apply l)
  have a := (withDensity_apply (μ := Measure.pi fun _ : Fin L => ρ) (fun y : Fin L → ℝ => ∏ l, f l (y l)) ms).trans (lintegral_indicator (μ := Measure.pi fun _ : Fin L => ρ) ms (fun y : Fin L → ℝ => ∏ l, f l (y l))).symm
  refine (a.trans ((lintegral_congr fun y => congrFun e y).trans h)).trans ?_
  refine prod_congr rfl fun l _ => ?_
  rw [withDensity_apply _ (hs l), ← lintegral_indicator (hs l)]
  exact (measurePreserving_eval (fun _ : Fin L => ρ) l).lintegral_comp (f0 l)

lemma densities {L : ℕ} (hv : v ≠ 0) (m : Fin L → ℝ) : Measure.pi (fun l => gaussianReal (m l) v) = (Measure.pi fun _ : Fin L => gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp (∑ l, (m l * y l - m l ^ 2 / 2) / v)) := by
  have p1 : ∀ l, IsProbabilityMeasure ((gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp ((m l * y - m l ^ 2 / 2) / v))) := fun l => by rw [← density hv]; infer_instance
  have h := pi_density (gaussianReal 0 v) (f := fun l y => ENNReal.ofReal (Real.exp ((m l * y - m l ^ 2 / 2) / v))) fun l => by fun_prop
  simp only [← density hv] at h
  rw [h]
  congr 1
  funext y
  rw [Real.exp_sum, ENNReal.ofReal_prod_of_nonneg fun _ _ => (Real.exp_nonneg _)]

lemma tail (hv : v ≠ 0) {m m₀ R : ℝ} (hm : |m| ≤ m₀) (hR : m₀ ≤ R) : gaussianReal m v {y | R < |y|} ≤ ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v))) := by
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  have hm' := abs_le.1 hm
  have g : ∀ t, mgf id (gaussianReal m v) t = Real.exp (m * t + v * t ^ 2 / 2) := fun t => by
    rw [mgf_gaussianReal (p := gaussianReal m v) (X := id) (μ := m) (v := v) (by simp)]
  have t0 : 0 ≤ (R - m₀) / v := div_nonneg (by linarith) v0.le
  have ex : ∀ a : ℝ, a ≤ m₀ → -((R - m₀) / v) * R + (a * ((R - m₀) / v) + v * ((R - m₀) / v) ^ 2 / 2) ≤ -(R - m₀) ^ 2 / (2 * v) := fun a ha => by
    have e : -((R - m₀) / v) * R + (m₀ * ((R - m₀) / v) + v * ((R - m₀) / v) ^ 2 / 2) = -(R - m₀) ^ 2 / (2 * v) := by field_simp; ring
    rw [← e]; gcongr
  have up : (gaussianReal m v).real {y | R ≤ id y} ≤ Real.exp (-(R - m₀) ^ 2 / (2 * v)) := by
    refine (measure_ge_le_exp_mul_mgf (X := id) R (t := (R - m₀) / v) t0 (integrable_exp_mul_gaussianReal _)).trans ?_
    rw [g, ← Real.exp_add]
    exact Real.exp_le_exp.2 (ex m hm'.2)
  have low : (gaussianReal m v).real {y | id y ≤ -R} ≤ Real.exp (-(R - m₀) ^ 2 / (2 * v)) := by
    refine (measure_le_le_exp_mul_mgf (X := id) (-R) (t := -((R - m₀) / v)) (by linarith) (integrable_exp_mul_gaussianReal _)).trans ?_
    rw [g, ← Real.exp_add]
    refine Real.exp_le_exp.2 (le_trans (le_of_eq ?_) (ex (-m) (by linarith)))
    ring
  have sub : {y : ℝ | R < |y|} ⊆ {y | R ≤ id y} ∪ {y | id y ≤ -R} := fun y hy => by
    rcases lt_abs.1 (show R < |y| from hy) with h | h
    · exact Or.inl h.le
    · exact Or.inr (show y ≤ -R by linarith)
  refine (measure_mono sub).trans ((measure_union_le _ _).trans ?_)
  rw [two_mul, ENNReal.ofReal_add (Real.exp_nonneg _) (Real.exp_nonneg _)]
  exact add_le_add ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (Real.exp_nonneg _)).2 up) ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (Real.exp_nonneg _)).2 low)
end Noise
/-! ## The course of an episode, and its law -/

/-- **A course**: a start, and the `h` places come to after it, each `d` numbers. -/
def Path (E : Type) (d : ℕ) : ℕ → Type
  | 0 => E
  | h + 1 => Path E d h × (Fin d → ℝ)

instance pathSpace (E : Type) [i : MeasurableSpace E] (d : ℕ) : ∀ h, MeasurableSpace (Path E d h)
  | 0 => i
  | h + 1 => @Prod.instMeasurableSpace _ _ (pathSpace E d h) _

instance pathGen (E : Type) [MeasurableSpace E] [i : MeasurableSpace.CountablyGenerated E] (d : ℕ) : ∀ h, MeasurableSpace.CountablyGenerated (Path E d h)
  | 0 => i
  | h + 1 => by
    have := pathGen E d h
    exact inferInstanceAs (MeasurableSpace.CountablyGenerated (Path E d h × (Fin d → ℝ)))

section Kicks
variable {d : ℕ} {v : ℝ≥0}

/-- Normal noise in each of `d` directions, by itself, about the place `a`. -/
noncomputable def kick (v : ℝ≥0) (a : Fin d → ℝ) : Measure (Fin d → ℝ) := Measure.pi fun i => gaussianReal (a i) v
instance (a : Fin d → ℝ) : IsProbabilityMeasure (kick v a) := by unfold kick; infer_instance

/-- The odds of `y` for the mean `a` against the mean `0`, in logs. -/
noncomputable def tilt (v : ℝ≥0) (a y : Fin d → ℝ) : ℝ := ∑ i, (a i * y i - a i ^ 2 / 2) / v

@[fun_prop] lemma tilt_meas {X : Type*} [MeasurableSpace X] {f g : X → Fin d → ℝ} (hf : Measurable f) (hg : Measurable g) : Measurable fun x => tilt v (f x) (g x) := by
  unfold tilt; fun_prop

lemma kick_density (hv : v ≠ 0) (a : Fin d → ℝ) : kick v a = (kick v 0).withDensity fun y => ex (tilt v a y) := densities hv a

lemma tilt_one (hv : v ≠ 0) (a : Fin d → ℝ) : ∫⁻ y, ex (tilt v a y) ∂kick v 0 = 1 := by
  have := measure_univ (μ := kick v a)
  rwa [kick_density hv, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at this

/-- The odds of one mean against another, to a power, in the mean. -/
lemma tilt_moment (hv : v ≠ 0) (l : ℝ) (a b : Fin d → ℝ) :
    ∫⁻ y, ex (l * (tilt v a y - tilt v b y) + tilt v a y) ∂kick v 0 = ex ((l ^ 2 + l) * ∑ i, (a i - b i) ^ 2 / (2 * v)) := by
  have v0 : (v : ℝ) ≠ 0 := by exact_mod_cast hv
  have e : ∀ y, l * (tilt v a y - tilt v b y) + tilt v a y = tilt v (fun i => l * (a i - b i) + a i) y + (l ^ 2 + l) * ∑ i, (a i - b i) ^ 2 / (2 * v) := fun y => by
    simp only [tilt]
    rw [← sum_sub_distrib, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by field_simp; ring
  simp only [e, ex_add]
  rw [lintegral_mul_const _ (by fun_prop), tilt_one hv, one_mul]

noncomputable def kicks (v : ℝ≥0) (hv : v ≠ 0) : Kernel (Fin d → ℝ) (Fin d → ℝ) where
  toFun := kick v
  measurable' := by
    refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
    have : (fun a : Fin d → ℝ => kick v a s) = fun a => ∫⁻ y, s.indicator (fun y => ex (tilt v a y)) y ∂kick v 0 := by
      funext a; rw [kick_density hv, withDensity_apply _ hs, lintegral_indicator hs]
    rw [this]
    have m : Measurable fun q : (Fin d → ℝ) × (Fin d → ℝ) => (Prod.snd ⁻¹' s).indicator (fun q : (Fin d → ℝ) × (Fin d → ℝ) => ex (tilt v q.1 q.2)) q := Measurable.indicator (by fun_prop) (measurable_snd hs)
    exact m.lintegral_prod_right'
instance (hv : v ≠ 0) : IsMarkovKernel (kicks (d := d) v hv) := ⟨fun a => inferInstanceAs (IsProbabilityMeasure (kick v a))⟩

/-- **Two means that are near show nearly the same**, for whatever is counted. -/
lemma kick_near (hv : v ≠ 0) (a b : Fin d → ℝ) {θ : ℝ} (θ0 : 0 < θ) {F : (Fin d → ℝ) → ℝ≥0∞} (hF : Measurable F) {K : ℝ≥0∞} (hK : ∀ y, F y ≤ K) :
    ∫⁻ y, F y ∂kick v a ≤ ∫⁻ y, F y ∂kick v b + K * ENNReal.ofReal (θ / 2 + (Real.exp (∑ i, (a i - b i) ^ 2 / v) - 1) / (2 * θ)) := by
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  set E := Real.exp (∑ i, (a i - b i) ^ 2 / v) with hE
  have E1 : 1 ≤ E := Real.one_le_exp (sum_nonneg fun _ _ => by positivity)
  let p := fun y => Real.exp (tilt v a y)
  let q := fun y => Real.exp (tilt v b y)
  have mp : Measurable p := by fun_prop
  have mq : Measurable q := by fun_prop
  have gap : ∫⁻ y, ENNReal.ofReal (p y - q y) ∂kick v 0 ≤ ENNReal.ofReal (θ / 2 + (E - 1) / (2 * θ)) := by
    have h1 : ∫⁻ y, (ENNReal.ofReal (p y - q y) + ENNReal.ofReal θ⁻¹ * ex (tilt v a y)) ∂kick v 0 ≤ ∫⁻ y, (ENNReal.ofReal (θ / 2 + (2 * θ)⁻¹) * ex (tilt v b y) + ENNReal.ofReal (2 * θ)⁻¹ * ex (1 * (tilt v a y - tilt v b y) + tilt v a y)) ∂kick v 0 := lintegral_mono fun y => by
      have p0 : 0 < p y := Real.exp_pos _
      have q0 : 0 < q y := Real.exp_pos _
      have r : Real.exp (1 * (tilt v a y - tilt v b y) + tilt v a y) = p y ^ 2 / q y := by
        simp only [p, q]; rw [← Real.exp_natCast_mul, ← Real.exp_sub]; congr 1; push_cast; ring
      simp only [ex]
      rw [r, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
      refine le_trans ?_ (ENNReal.ofReal_add (p := (θ / 2 + (2 * θ)⁻¹) * q y) (q := (2 * θ)⁻¹ * (p y ^ 2 / q y)) (mul_nonneg (by positivity) q0.le) (mul_nonneg (by positivity) (div_nonneg (sq_nonneg _) q0.le))).le
      have key : p y - q y + θ⁻¹ * p y ≤ (θ / 2 + (2 * θ)⁻¹) * q y + (2 * θ)⁻¹ * (p y ^ 2 / q y) := by
        have : (θ / 2 + (2 * θ)⁻¹) * q y + (2 * θ)⁻¹ * (p y ^ 2 / q y) - (p y - q y + θ⁻¹ * p y) = ((p y - q y) - θ * q y) ^ 2 / (2 * θ * q y) := by field_simp; ring
        have h2 : 0 ≤ ((p y - q y) - θ * q y) ^ 2 / (2 * θ * q y) := by positivity
        linarith
      rcases le_total 0 (p y - q y) with h | h
      · change ENNReal.ofReal (p y - q y) + ENNReal.ofReal (θ⁻¹ * p y) ≤ _
        rw [← ENNReal.ofReal_add h (mul_nonneg (by positivity) p0.le)]
        exact ENNReal.ofReal_le_ofReal key
      · rw [ENNReal.ofReal_of_nonpos h, zero_add]
        refine ENNReal.ofReal_le_ofReal ?_
        change θ⁻¹ * p y ≤ (θ / 2 + (2 * θ)⁻¹) * q y + (2 * θ)⁻¹ * (p y ^ 2 / q y)
        have : (θ / 2 + (2 * θ)⁻¹) * q y + (2 * θ)⁻¹ * (p y ^ 2 / q y) - θ⁻¹ * p y = θ / 2 * q y + (p y - q y) ^ 2 / (2 * θ * q y) := by field_simp; ring
        have h2 : 0 ≤ θ / 2 * q y + (p y - q y) ^ 2 / (2 * θ * q y) := by positivity
        linarith
    rw [lintegral_add_right _ (by fun_prop), lintegral_add_right _ (by fun_prop), lintegral_const_mul _ (by fun_prop), lintegral_const_mul _ (by fun_prop), lintegral_const_mul _ (by fun_prop), tilt_one hv, tilt_one hv, tilt_moment hv, mul_one, mul_one] at h1
    have e1 : ex ((1 ^ 2 + 1) * ∑ i, (a i - b i) ^ 2 / (2 * v)) = ENNReal.ofReal E := by
      rw [ex, hE, mul_sum]; congr 2; exact sum_congr rfl fun i _ => by field_simp; ring
    rw [e1, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)] at h1
    have h3 := ENNReal.le_sub_of_add_le_right ENNReal.ofReal_ne_top h1
    rw [← ENNReal.ofReal_sub _ (by positivity)] at h3
    refine h3.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
    field_simp; ring
  have mg : Measurable fun y => ENNReal.ofReal (p y - q y) := (mp.sub mq).ennreal_ofReal
  have mP : Measurable fun y => ex (tilt v a y) := by fun_prop
  have mQ : Measurable fun y => ex (tilt v b y) := by fun_prop
  rw [kick_density hv a, kick_density hv b, lintegral_withDensity_eq_lintegral_mul _ mP hF, lintegral_withDensity_eq_lintegral_mul _ mQ hF]
  calc _ ≤ ∫⁻ y, (ex (tilt v b y) * F y + K * ENNReal.ofReal (p y - q y)) ∂kick v 0 := lintegral_mono fun y => by
        have : ex (tilt v a y) ≤ ex (tilt v b y) + ENNReal.ofReal (p y - q y) := by
          simp only [ex]
          rcases le_total 0 (p y - q y) with h | h
          · rw [← ENNReal.ofReal_add (Real.exp_nonneg _) h]; exact ENNReal.ofReal_le_ofReal (by simp only [p, q]; linarith)
          · exact (ENNReal.ofReal_le_ofReal (by simp only [p, q] at h; linarith)).trans le_self_add
        calc _ ≤ (ex (tilt v b y) + ENNReal.ofReal (p y - q y)) * F y := mul_le_mul_left this _
          _ = ex (tilt v b y) * F y + ENNReal.ofReal (p y - q y) * F y := add_mul _ _ _
          _ ≤ _ := by rw [mul_comm K]; gcongr; exact hK y
    _ = ∫⁻ y, ex (tilt v b y) * F y ∂kick v 0 + K * ∫⁻ y, ENNReal.ofReal (p y - q y) ∂kick v 0 := by
        have m1 : Measurable fun y => ex (tilt v b y) * F y := mQ.mul hF
        rw [lintegral_add_left m1, lintegral_const_mul _ mg]
    _ ≤ _ := by gcongr; exact le_rfl

/-- Against noise of twice the variance the odds are bounded. -/
lemma wide_density (hv : v ≠ 0) (m : ℝ) : gaussianReal m v = (gaussianReal 0 (2 * v)).withDensity fun y => ENNReal.ofReal (√2 * Real.exp (y ^ 2 / (4 * v) - (y - m) ^ 2 / (2 * v))) := by
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  rw [gaussianReal_of_var_ne_zero _ hv, gaussianReal_of_var_ne_zero _ (mul_ne_zero two_ne_zero hv), ← withDensity_mul _ (measurable_gaussianPDF _ _) (by fun_prop)]
  congr 1
  funext y
  simp only [Pi.mul_apply, gaussianPDF, gaussianPDFReal]
  rw [← ENNReal.ofReal_mul (by positivity)]
  congr 1
  have e1 : √(2 * Real.pi * ((2 * v : ℝ≥0) : ℝ)) = √2 * √(2 * Real.pi * v) := by
    rw [← Real.sqrt_mul (by norm_num)]; congr 1; push_cast; ring
  have e2 : Real.exp (-(y - m) ^ 2 / (2 * v)) = Real.exp (-(y - 0) ^ 2 / (2 * ((2 * v : ℝ≥0) : ℝ))) * Real.exp (y ^ 2 / (4 * v) - (y - m) ^ 2 / (2 * v)) := by
    rw [← Real.exp_add]; congr 1; push_cast; field_simp; ring
  rw [e1, e2, mul_inv]
  have : √2 ≠ 0 := by positivity
  field_simp

/-- How much, at most. -/
noncomputable def much (d : ℕ) (v : ℝ≥0) (m₀ : ℝ) : ℝ≥0∞ := (ENNReal.ofReal (√2 * Real.exp (m₀ ^ 2 / (2 * v)))) ^ d
lemma much_top (d : ℕ) (v : ℝ≥0) (m₀ : ℝ) : much d v m₀ ≠ ⊤ := by unfold much; finiteness

lemma kick_wide (hv : v ≠ 0) {a : Fin d → ℝ} {m₀ : ℝ} (ha : ∀ i, |a i| ≤ m₀) (F : (Fin d → ℝ) → ℝ≥0∞) : ∫⁻ y, F y ∂kick v a ≤ much d v m₀ * ∫⁻ y, F y ∂kick (2 * v) 0 := by
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  have p1 : ∀ i, IsProbabilityMeasure ((gaussianReal 0 (2 * v)).withDensity fun y => ENNReal.ofReal (√2 * Real.exp (y ^ 2 / (4 * v) - (y - a i) ^ 2 / (2 * v)))) := fun i => by rw [← wide_density hv]; infer_instance
  have h := pi_density (gaussianReal 0 (2 * v)) (f := fun i y => ENNReal.ofReal (√2 * Real.exp (y ^ 2 / (4 * v) - (y - a i) ^ 2 / (2 * v)))) fun i => by fun_prop
  simp only [← wide_density hv] at h
  have le : kick v a ≤ much d v m₀ • kick (2 * v) (0 : Fin d → ℝ) := by
    rw [kick, h, ← withDensity_const]
    refine withDensity_mono (Filter.Eventually.of_forall fun y => ?_)
    refine (prod_le_pow_card _ _ (ENNReal.ofReal (√2 * Real.exp (m₀ ^ 2 / (2 * v)))) fun i _ => ?_).trans (by simp [much])
    refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (Real.sqrt_nonneg _))
    have h1 : a i ^ 2 ≤ m₀ ^ 2 := sq_le_sq' (abs_le.1 (ha i)).1 (abs_le.1 (ha i)).2
    have h2 : a i ^ 2 / (2 * v) - (y i ^ 2 / (4 * v) - (y i - a i) ^ 2 / (2 * v)) = (y i - 2 * a i) ^ 2 / (4 * v) := by field_simp; ring
    have h3 : 0 ≤ (y i - 2 * a i) ^ 2 / (4 * v) := by positivity
    have h4 : a i ^ 2 / (2 * v) ≤ m₀ ^ 2 / (2 * v) := by gcongr
    linarith
  exact (lintegral_mono' le le_rfl).trans (by rw [lintegral_smul_measure]; rfl)
end Kicks

section Law
variable {W U : Type*} {E : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace E] {d : ℕ} {v : ℝ≥0}

/-- **The law of the course.** The start is drawn from `ν₀`; after the course `x` the next place is `m h (w, u, x)` and normal noise of variance `v` in each direction. -/
noncomputable def law (ν₀ : Measure E) (hv : v ≠ 0) {m : ∀ h, W × U × Path E d h → Fin d → ℝ} (mm : ∀ h, Measurable (m h)) : ∀ h, Kernel (W × U) (Path E d h)
  | 0 => Kernel.const _ ν₀
  | h + 1 => law ν₀ hv mm h ⊗ₖ (kicks v hv).comap (fun q : (W × U) × Path E d h => m h (q.1.1, q.1.2, q.2)) ((mm h).comp (by fun_prop))

variable {ν₀ : Measure E} [IsProbabilityMeasure ν₀] {hv : v ≠ 0} {m m' : ∀ h, W × U × Path E d h → Fin d → ℝ} {mm : ∀ h, Measurable (m h)} {mm' : ∀ h, Measurable (m' h)}

instance law_one : ∀ h, IsMarkovKernel (law ν₀ hv mm h)
  | 0 => inferInstanceAs (IsMarkovKernel (Kernel.const (W × U) ν₀))
  | h + 1 => by
    have := law_one h
    have : IsMarkovKernel ((kicks v hv).comap (fun q : (W × U) × Path E d h => m h (q.1.1, q.1.2, q.2)) ((mm h).comp (by fun_prop))) := inferInstance
    exact inferInstanceAs (IsMarkovKernel (law ν₀ hv mm h ⊗ₖ (kicks v hv).comap (fun q : (W × U) × Path E d h => m h (q.1.1, q.1.2, q.2)) ((mm h).comp (by fun_prop))))

lemma lint_law (h : ℕ) (w : W) (u : U) {F : Path E d (h + 1) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ x, F x ∂law ν₀ hv mm (h + 1) (w, u) = ∫⁻ x, ∫⁻ y, F (x, y) ∂kick v (m h (w, u, x)) ∂law ν₀ hv mm h (w, u) := by
  rw [law]; exact Kernel.lintegral_compProd _ _ _ hF

lemma kick_int_meas (hv : v ≠ 0) {X : Type*} [MeasurableSpace X] {a : X → Fin d → ℝ} (ma : Measurable a) {F : X × (Fin d → ℝ) → ℝ≥0∞} (hF : Measurable F) : Measurable fun x => ∫⁻ y, F (x, y) ∂kick v (a x) :=
  Measurable.lintegral_kernel_prod_right' (κ := (kicks v hv).comap a ma) (f := F) hF

/-- Courses of noise alone, of variance `s` about `0`. -/
noncomputable def noise (ν₀ : Measure E) (s : ℝ≥0) : ∀ h, Measure (Path E d h)
  | 0 => ν₀
  | h + 1 => (noise ν₀ s h).prod (kick s 0)
instance noise_one (s : ℝ≥0) : ∀ h, IsProbabilityMeasure (noise (d := d) ν₀ s h)
  | 0 => inferInstanceAs (IsProbabilityMeasure ν₀)
  | h + 1 => by have := noise_one s h; rw [noise]; exact inferInstanceAs (IsProbabilityMeasure ((noise ν₀ s h).prod _))

lemma lint_noise (s : ℝ≥0) (h : ℕ) {F : Path E d (h + 1) → ℝ≥0∞} (hF : Measurable F) : ∫⁻ x, F x ∂noise ν₀ s (h + 1) = ∫⁻ x, ∫⁻ y, F (x, y) ∂kick s 0 ∂noise ν₀ s h := by
  rw [noise]; exact lintegral_prod _ hF.aemeasurable

/-- The odds of a course against noise alone, in logs. -/
noncomputable def odds (v : ℝ≥0) (m : ∀ h, W × U × Path E d h → Fin d → ℝ) : ∀ h, W × U × Path E d h → ℝ
  | 0, _ => 0
  | h + 1, q => odds v m h (q.1, q.2.1, q.2.2.1) + tilt v (m h (q.1, q.2.1, q.2.2.1)) q.2.2.2

lemma odds_meas (mm : ∀ h, Measurable (m h)) : ∀ h, Measurable (odds v m h)
  | 0 => measurable_const
  | h + 1 => by
    have := odds_meas mm h
    have := mm h
    have h1 : Measurable fun q : W × U × (Path E d h × (Fin d → ℝ)) => (q.1, q.2.1, q.2.2.1) := by fun_prop
    exact ((odds_meas mm h).comp h1).add (tilt_meas ((mm h).comp h1) (by fun_prop : Measurable fun q : W × U × (Path E d h × (Fin d → ℝ)) => q.2.2.2))

/-- **The law has these odds.** -/
lemma law_density (h : ℕ) (w : W) (u : U) : law ν₀ hv mm h (w, u) = (noise ν₀ v h).withDensity fun x => ex (odds v m h (w, u, x)) := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  have mo : ∀ h, Measurable fun x : Path E d h => ex (odds v m h (w, u, x)) := fun h => ex_meas.comp ((odds_meas mm h).comp (by fun_prop))
  rw [lintegral_withDensity_eq_lintegral_mul _ (mo h) hF]
  induction h with
  | zero => simp only [Pi.mul_apply, odds, ex_zero, one_mul]; rfl
  | succ h ih =>
    have mt : Measurable fun q : Path E d h × (Fin d → ℝ) => ex (tilt v (m h (w, u, q.1)) q.2) := by
      have := (mm h).comp (by fun_prop : Measurable fun q : Path E d h × (Fin d → ℝ) => (w, u, q.1))
      exact ex_meas.comp (tilt_meas this measurable_snd)
    have hF' : Measurable fun q : Path E d h × (Fin d → ℝ) => F q := hF
    rw [lint_law h w u hF, ih _ (kick_int_meas hv (a := fun x => m h (w, u, x)) ((mm h).comp (by fun_prop)) hF'), lint_noise v h ((mo (h + 1)).mul hF)]
    refine lintegral_congr fun x => ?_
    simp only [Pi.mul_apply]
    have m1 : Measurable fun y => ex (tilt v (m h (w, u, x)) y) := by fun_prop
    have m2 : Measurable fun y => F (x, y) := hF'.comp measurable_prodMk_left
    rw [kick_density hv (m h (w, u, x)), lintegral_withDensity_eq_lintegral_mul _ m1 m2, ← lintegral_const_mul _ (m1.mul m2)]
    refine lintegral_congr fun y => ?_
    change ex (odds v m h (w, u, x)) * (ex (tilt v (m h (w, u, x)) y) * F (x, y)) = ex (odds v m h (w, u, x) + tilt v (m h (w, u, x)) y) * F (x, y)
    rw [ex_add, mul_assoc]

/-- The odds of a course by one rule for the means against another, to a power, in the mean. -/
lemma odds_moment (mm : ∀ h, Measurable (m h)) (mm' : ∀ h, Measurable (m' h)) (hv : v ≠ 0) {l s : ℝ} (l0 : 0 ≤ l) (w : W) (u : U) (hs : ∀ h x, ∑ i, (m h (w, u, x) i - m' h (w, u, x) i) ^ 2 ≤ s) (h : ℕ) :
    ∫⁻ x, ex (l * (odds v m h (w, u, x) - odds v m' h (w, u, x)) + odds v m h (w, u, x)) ∂noise ν₀ v h ≤ ex (h * ((l ^ 2 + l) * (s / (2 * v)))) := by
  have mo : ∀ h, Measurable fun x : Path E d h => odds v m h (w, u, x) := fun h => (odds_meas mm h).comp (by fun_prop)
  have mo' : ∀ h, Measurable fun x : Path E d h => odds v m' h (w, u, x) := fun h => (odds_meas mm' h).comp (by fun_prop)
  have mG : ∀ h, Measurable fun x : Path E d h => ex (l * (odds v m h (w, u, x) - odds v m' h (w, u, x)) + odds v m h (w, u, x)) := fun h => by
    have := mo h; have := mo' h; fun_prop
  induction h with
  | zero => simp only [odds, sub_zero, mul_zero, add_zero, ex_zero]; rw [lintegral_const, measure_univ]; simp [ex_zero]
  | succ h ih =>
    rw [lint_noise v h (mG (h + 1))]
    calc _ = ∫⁻ x, ex (l * (odds v m h (w, u, x) - odds v m' h (w, u, x)) + odds v m h (w, u, x)) * ex ((l ^ 2 + l) * ∑ i, (m h (w, u, x) i - m' h (w, u, x) i) ^ 2 / (2 * v)) ∂noise ν₀ v h := lintegral_congr fun x => by
          rw [← tilt_moment hv, ← lintegral_const_mul _ (by fun_prop)]
          refine lintegral_congr fun y => ?_
          rw [← ex_add]; simp only [odds]; congr 1; ring
      _ ≤ ∫⁻ x, ex (l * (odds v m h (w, u, x) - odds v m' h (w, u, x)) + odds v m h (w, u, x)) * ex ((l ^ 2 + l) * (s / (2 * v))) ∂noise ν₀ v h := lintegral_mono fun x => by
          refine mul_le_mul_right (ex_le ?_) _
          rw [← sum_div]
          gcongr; exact hs h x
      _ ≤ _ := by
          rw [lintegral_mul_const _ (mG h)]
          refine (mul_le_mul_left ih _).trans (le_of_eq ?_)
          rw [← ex_add]; congr 1; push_cast; ring

/-- The law is nowhere more than `much ^ h` times that of wider noise, in any world and for any way. -/
lemma law_wide {m₀ : ℝ} (hm : ∀ h q i, |m h q i| ≤ m₀) (h : ℕ) (w : W) (u : U) {F : Path E d h → ℝ≥0∞} (hF : Measurable F) : ∫⁻ x, F x ∂law ν₀ hv mm h (w, u) ≤ much d v m₀ ^ h * ∫⁻ x, F x ∂noise ν₀ (2 * v) h := by
  induction h with
  | zero => rw [pow_zero, one_mul]; exact le_rfl
  | succ h ih =>
    have hF' : Measurable fun q : Path E d h × (Fin d → ℝ) => F q := hF
    have m1 : Measurable fun x : Path E d h => ∫⁻ y, F (x, y) ∂kick (2 * v) 0 := hF'.lintegral_prod_right'
    rw [lint_law h w u hF, lint_noise _ h hF]
    calc _ ≤ ∫⁻ x, much d v m₀ * ∫⁻ y, F (x, y) ∂kick (2 * v) 0 ∂law ν₀ hv mm h (w, u) := lintegral_mono fun x => kick_wide hv (hm h _) _
      _ = much d v m₀ * ∫⁻ x, ∫⁻ y, F (x, y) ∂kick (2 * v) 0 ∂law ν₀ hv mm h (w, u) := lintegral_const_mul _ m1
      _ ≤ much d v m₀ * (much d v m₀ ^ h * ∫⁻ x, ∫⁻ y, F (x, y) ∂kick (2 * v) 0 ∂noise ν₀ (2 * v) h) := mul_le_mul_right (ih m1) _
      _ = _ := by rw [pow_succ]; ring

/-- **Two ways whose next places are near, in the mean over wide noise, have nearly the same courses, in every world.** -/
lemma law_near {m₀ : ℝ} (hm : ∀ h q i, |m h q i| ≤ m₀) (w : W) (u u' : U) {q : ∀ h, Path E d h → ℝ≥0∞} (mq : ∀ h, Measurable (q h))
    (hq : ∀ h x (F : (Fin d → ℝ) → ℝ≥0∞), Measurable F → ∀ K, (∀ y, F y ≤ K) → ∫⁻ y, F y ∂kick v (m h (w, u', x)) ≤ ∫⁻ y, F y ∂kick v (m h (w, u, x)) + K * q h x) (h : ℕ) :
    ∀ F : Path E d h → ℝ≥0∞, Measurable F → ∀ K, (∀ x, F x ≤ K) → ∫⁻ x, F x ∂law ν₀ hv mm h (w, u') ≤ ∫⁻ x, F x ∂law ν₀ hv mm h (w, u) + K * ∑ j ∈ range h, much d v m₀ ^ j * ∫⁻ x, q j x ∂noise ν₀ (2 * v) j := by
  induction h with
  | zero => intro F _ K _; exact le_self_add
  | succ h ih =>
    intro F hF K hK
    have hF' : Measurable fun q : Path E d h × (Fin d → ℝ) => F q := hF
    have mG : ∀ u, Measurable fun x : Path E d h => ∫⁻ y, F (x, y) ∂kick v (m h (w, u, x)) := fun u => kick_int_meas hv ((mm h).comp (by fun_prop)) hF'
    rw [lint_law h w u hF, lint_law h w u' hF]
    calc _ ≤ ∫⁻ x, (∫⁻ y, F (x, y) ∂kick v (m h (w, u, x)) + K * q h x) ∂law ν₀ hv mm h (w, u') := lintegral_mono fun x => hq h x _ (hF'.comp measurable_prodMk_left) K fun y => hK _
      _ = ∫⁻ x, ∫⁻ y, F (x, y) ∂kick v (m h (w, u, x)) ∂law ν₀ hv mm h (w, u') + K * ∫⁻ x, q h x ∂law ν₀ hv mm h (w, u') := by
          rw [lintegral_add_left (mG u), lintegral_const_mul _ (mq h)]
      _ ≤ (∫⁻ x, ∫⁻ y, F (x, y) ∂kick v (m h (w, u, x)) ∂law ν₀ hv mm h (w, u) + K * ∑ j ∈ range h, much d v m₀ ^ j * ∫⁻ x, q j x ∂noise ν₀ (2 * v) j) + K * (much d v m₀ ^ h * ∫⁻ x, q h x ∂noise ν₀ (2 * v) h) := by
          refine add_le_add (ih _ (mG u) K fun x => (lintegral_mono fun y => hK _).trans (by rw [lintegral_const, measure_univ, mul_one])) (mul_le_mul_right (law_wide hm h w u' (mq h)) _)
      _ = _ := by rw [sum_range_succ]; ring

/-- A place beyond `R` in some direction, somewhere on the course after the start. -/
def wild (E : Type) (d : ℕ) (R : ℝ) : ∀ h, Set (Path E d h)
  | 0 => ∅
  | h + 1 => {x | x.1 ∈ wild E d R h ∨ ∃ i, R < |x.2 i|}

lemma wild_meas (R : ℝ) : ∀ h, MeasurableSet (wild E d R h)
  | 0 => MeasurableSet.empty
  | h + 1 => by
    have h1 : MeasurableSet (Prod.fst ⁻¹' wild E d R h : Set (Path E d h × (Fin d → ℝ))) := measurable_fst (wild_meas R h)
    have h2 : MeasurableSet (⋃ i, {x : Path E d h × (Fin d → ℝ) | R < |x.2 i|}) := MeasurableSet.iUnion fun i => measurableSet_lt measurable_const (by fun_prop)
    have e : wild E d R (h + 1) = Prod.fst ⁻¹' wild E d R h ∪ ⋃ i, {x : Path E d h × (Fin d → ℝ) | R < |x.2 i|} := by
      ext x; exact or_congr Iff.rfl ⟨fun ⟨i, hi⟩ => Set.mem_iUnion.2 ⟨i, hi⟩, fun h => Set.mem_iUnion.1 h⟩
    rw [e]; exact h1.union h2

lemma wild_rare {m₀ R : ℝ} (hm : ∀ h q i, |m h q i| ≤ m₀) (hR : m₀ ≤ R) (h : ℕ) (w : W) (u : U) : law ν₀ hv mm h (w, u) (wild E d R h) ≤ h * (d * ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v)))) := by
  set β := ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v)))
  induction h with
  | zero => simp [wild]
  | succ h ih =>
    have mw : Measurable ((wild E d R (h + 1)).indicator (1 : Path E d (h + 1) → ℝ≥0∞)) := measurable_const.indicator (wild_meas R _)
    have mw' : Measurable ((wild E d R h).indicator (1 : Path E d h → ℝ≥0∞)) := measurable_const.indicator (wild_meas R _)
    rw [← lintegral_indicator_one (wild_meas R _), lint_law h w u mw]
    have one : ∀ a : Fin d → ℝ, (∀ i, |a i| ≤ m₀) → kick v a {y | ∃ i, R < |y i|} ≤ d * β := fun a ha => by
      have : {y : Fin d → ℝ | ∃ i, R < |y i|} = ⋃ i, {y | R < |y i|} := by ext; simp
      rw [this]
      refine (measure_iUnion_fintype_le _ _).trans ((sum_le_card_nsmul _ _ β fun i _ => ?_).trans (by simp))
      have h1 := (measurePreserving_eval (fun i => gaussianReal (a i) v) i).measure_preimage (s := {y : ℝ | R < |y|}) (measurableSet_lt measurable_const (by fun_prop)).nullMeasurableSet
      exact h1.trans_le (tail hv (ha i) hR)
    calc _ ≤ ∫⁻ x, ((wild E d R h).indicator 1 x + d * β) ∂law ν₀ hv mm h (w, u) := lintegral_mono fun x => by
          have ms : MeasurableSet {y : Fin d → ℝ | ∃ i, R < |y i|} := by
            have : {y : Fin d → ℝ | ∃ i, R < |y i|} = ⋃ i, {y | R < |y i|} := by ext; simp
            rw [this]; exact MeasurableSet.iUnion fun i => measurableSet_lt measurable_const (by fun_prop)
          calc _ ≤ ∫⁻ y, ((wild E d R h).indicator 1 x + {y : Fin d → ℝ | ∃ i, R < |y i|}.indicator 1 y) ∂kick v (m h (w, u, x)) := lintegral_mono fun y => by
                by_cases a : (x, y) ∈ wild E d R (h + 1)
                · refine (Set.indicator_of_mem a _).le.trans ?_
                  rcases a with a | a
                  · rw [Set.indicator_of_mem a]; exact le_self_add
                  · rw [Set.indicator_of_mem (s := {y : Fin d → ℝ | ∃ i, R < |y i|}) a]; exact le_add_self
                · exact (Set.indicator_of_notMem a _).le.trans zero_le
            _ = (wild E d R h).indicator 1 x + kick v (m h (w, u, x)) {y | ∃ i, R < |y i|} := by
                rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, lintegral_indicator_one ms]
            _ ≤ _ := by gcongr; exact one _ (hm h _)
      _ = law ν₀ hv mm h (w, u) (wild E d R h) + d * β := by
          rw [lintegral_add_left mw', lintegral_const, measure_univ, mul_one, lintegral_indicator_one (wild_meas R _)]
      _ ≤ _ := (add_le_add ih le_rfl).trans (le_of_eq (by push_cast; ring))
end Law

/-! ## Countably many ways stand for all -/

/-- The functions with a mean, over a space made from countably many sets, are separable. Mathlib has it in general, as `Lp.SecondCountableTopology`; that file isn't among those compiled here. -/
lemma l1_sep {X : Type*} [mX : MeasurableSpace X] [MeasurableSpace.CountablyGenerated X] (ρ : Measure X) [IsFiniteMeasure ρ] : TopologicalSpace.SeparableSpace (Lp ℝ 1 ρ) := by
  let one : ∀ s, MeasurableSet s → Lp ℝ 1 ρ := fun s hs => indicatorConstLp 1 hs (measure_ne_top _ _) (1 : ℝ)
  let g := MeasurableSpace.natGeneratingSequence X
  have mg : ∀ n, MeasurableSet (g n) := MeasurableSpace.measurableSet_natGeneratingSequence
  let c : Finset ℕ → Set X := fun t => ⋂ i ∈ t, g i
  have mc : ∀ t, MeasurableSet (c t) := fun t => Finset.measurableSet_biInter t fun i _ => mg i
  let D : Set (Lp ℝ 1 ρ) := Set.range fun t => one (c t) (mc t)
  let V : Submodule ℝ (Lp ℝ 1 ρ) := (Submodule.span ℝ D).topologicalClosure
  have sV : TopologicalSpace.IsSeparable (V : Set (Lp ℝ 1 ρ)) := by
    rw [Submodule.topologicalClosure_coe]
    exact (Set.countable_range _).isSeparable.span.closure
  have cV : IsClosed (V : Set (Lp ℝ 1 ρ)) := Submodule.isClosed_topologicalClosure _
  have inD : ∀ t, one (c t) (mc t) ∈ V := fun t => Submodule.le_topologicalClosure _ (Submodule.subset_span ⟨t, rfl⟩)
  have gen : mX = MeasurableSpace.generateFrom (Set.range c) := by
    refine le_antisymm ?_ (MeasurableSpace.generateFrom_le (by rintro _ ⟨t, rfl⟩; exact mc t))
    conv_lhs => rw [← MeasurableSpace.generateFrom_natGeneratingSequence X]
    refine MeasurableSpace.generateFrom_mono ?_
    rintro _ ⟨n, rfl⟩
    exact ⟨{n}, by simp [c, g]⟩
  have pi : IsPiSystem (Set.range c) := by
    classical
    rintro _ ⟨t, rfl⟩ _ ⟨t', rfl⟩ -
    exact ⟨t ∪ t', by ext x; simp [c, or_imp, forall_and]⟩
  have join : ∀ s t (hs : MeasurableSet s) (ht : MeasurableSet t), Disjoint s t → one (s ∪ t) (hs.union ht) = one s hs + one t ht := fun s t hs ht h =>
    indicatorConstLp_disjoint_union hs ht (measure_ne_top _ _) (measure_ne_top _ _) h _
  have all : one Set.univ MeasurableSet.univ ∈ V := by
    have := inD ∅
    have e : c ∅ = Set.univ := by simp [c]
    simpa only [e] using this
  have sets : ∀ s (hs : MeasurableSet s), one s hs ∈ V := fun s hs => by
    induction s, hs using MeasurableSpace.induction_on_inter gen pi with
    | empty => rw [show one ∅ MeasurableSet.empty = 0 from indicatorConstLp_empty]; exact V.zero_mem
    | basic t ht => obtain ⟨t, rfl⟩ := ht; exact inD t
    | compl t ht ih =>
      have h := join t tᶜ ht ht.compl disjoint_compl_right
      have : one tᶜ ht.compl = one Set.univ MeasurableSet.univ - one t ht := by
        rw [eq_sub_iff_add_eq', ← h]; simp only [Set.union_compl_self]
      rw [this]; exact V.sub_mem all ih
    | iUnion f hd hf ih =>
      have ma : ∀ n, MeasurableSet (Set.accumulate f n) := fun n => MeasurableSet.biUnion (Set.to_countable _) fun i _ => hf i
      have ac : ∀ n, one (Set.accumulate f n) (ma n) ∈ V := fun n => by
        induction n with
        | zero => simpa only [Set.accumulate_zero_nat] using ih 0
        | succ n ih' =>
          have h := join _ _ (ma n) (hf (n + 1)) (Set.disjoint_accumulate hd n.lt_succ_self)
          have e : Set.accumulate f (n + 1) = Set.accumulate f n ∪ f (n + 1) := Set.accumulate_succ f n
          simp only [e, h]
          exact V.add_mem ih' (ih _)
      refine cV.mem_of_tendsto (b := Filter.atTop) (tendsto_indicatorConstLp_set ENNReal.one_ne_top (ht := ma) (hμt := fun _ => measure_ne_top _ _) ?_) (Filter.Eventually.of_forall ac)
      have sub : ∀ n, Set.accumulate f n ⊆ ⋃ i, f i := fun n => Set.iUnion₂_subset fun i _ => Set.subset_iUnion f i
      have e : ∀ n, ρ (symmDiff (Set.accumulate f n) (⋃ i, f i)) = ρ (⋃ i, f i) - ρ (Set.accumulate f n) := fun n => by
        rw [symmDiff_of_le (sub n)]; exact measure_sdiff (sub n) (ma n).nullMeasurableSet (measure_ne_top _ _)
      simp only [e]
      have := ENNReal.Tendsto.sub (tendsto_const_nhds (x := ρ (⋃ i, f i))) (tendsto_measure_iUnion_accumulate (μ := ρ) (s := f)) (Or.inl (measure_ne_top _ _))
      rwa [tsub_self] at this
  have top : (V : Set (Lp ℝ 1 ρ)) = Set.univ := Set.eq_univ_of_forall fun f => by
    refine Lp.induction ENNReal.one_ne_top (motive := fun f => f ∈ V) (fun a s hs hμ => ?_) (fun f g _ _ _ h1 h2 => V.add_mem h1 h2) cV f
    have := V.smul_mem a (sets s hs)
    rw [Lp.simpleFunc.coe_indicatorConst]
    convert this using 1
    simp only [one]
    rw [indicatorConstLp, indicatorConstLp, ← MemLp.toLp_const_smul]
    congr 1
    funext x
    by_cases h : x ∈ s <;> simp [h]
  rw [top] at sV
  exact TopologicalSpace.isSeparable_univ_iff.1 sV

/-- **No topology on the ways is needed, nor that they be compact**: functions of the course with a mean are a separable space, so countably many of the ways come as near to every way as one likes, in the mean over a law fixed beforehand. The near one is chosen measurably. -/
lemma net {U J : Type*} [MeasurableSpace U] [Nonempty U] [Fintype J] {X : J → Type} [∀ j, MeasurableSpace (X j)] [∀ j, MeasurableSpace.CountablyGenerated (X j)] (ρ : ∀ j, Measure (X j)) [∀ j, IsFiniteMeasure (ρ j)]
    {g : ∀ j, U × X j → ℝ} (mg : ∀ j, Measurable (g j)) {b : ℝ} (hb : ∀ j q, |g j q| ≤ b) {τ : ℝ≥0∞} (τ0 : 0 < τ) :
    ∃ (way : ℕ → U) (near : U → ℕ), Measurable near ∧ ∀ u j, ∫⁻ x, ‖g j (u, x) - g j (way (near u), x)‖ₑ ∂ρ j < τ := by
  have ms : ∀ j u, Measurable fun x => g j (u, x) := fun j u => (mg j).comp measurable_prodMk_left
  have L : ∀ j u, MemLp (fun x => g j (u, x)) 1 (ρ j) := fun j u => MemLp.of_bound (ms j u).aestronglyMeasurable b (Filter.Eventually.of_forall fun x => hb j _)
  let Φ : U → ∀ j, Lp ℝ 1 (ρ j) := fun u j => (L j u).toLp _
  have sc : ∀ j, SecondCountableTopology (Lp ℝ 1 (ρ j)) := fun j => by
    have := l1_sep (ρ j)
    exact UniformSpace.secondCountable_of_separable _
  have : Nonempty (Set.range Φ) := ⟨⟨Φ (Classical.arbitrary U), Set.mem_range_self _⟩⟩
  let s := TopologicalSpace.denseSeq (Set.range Φ)
  have hs : ∀ n, ∃ u, Φ u = (s n : ∀ j, Lp ℝ 1 (ρ j)) := fun n => (s n).2
  choose way hway using hs
  have all : ∀ u, ∃ n, ∀ j, ∫⁻ x, ‖g j (u, x) - g j (way n, x)‖ₑ ∂ρ j < τ := fun u => by
    obtain ⟨y, hy, n, rfl⟩ := (TopologicalSpace.denseRange_denseSeq (Set.range Φ)).inter_open_nonempty (Metric.eball ⟨Φ u, Set.mem_range_self u⟩ τ) Metric.isOpen_eball ⟨_, Metric.mem_eball_self τ0⟩
    refine ⟨n, fun j => ?_⟩
    have h1 : edist (s n : ∀ j, Lp ℝ 1 (ρ j)) (Φ u) < τ := hy
    rw [← hway n, edist_comm] at h1
    have h2 := (edist_le_pi_edist (Φ u) (Φ (way n)) j).trans_lt h1
    rw [Lp.edist_toLp_toLp, eLpNorm_one_eq_lintegral_eNorm ((ms j u).sub (ms j (way n))).aestronglyMeasurable] at h2
    exact h2
  classical
  refine ⟨way, fun u => Nat.find (all u), measurable_find all fun n => ?_, fun u => Nat.find_spec (all u)⟩
  rw [Set.ofPred_forall]
  refine MeasurableSet.iInter fun j => measurableSet_lt ?_ measurable_const
  have : Measurable fun q : U × X j => ‖g j q - g j (way n, q.2)‖ₑ := ((mg j).sub ((ms j (way n)).comp measurable_snd)).eNorm
  exact this.lintegral_prod_right'

/-! ## Unknown moves -/

/-- **A body whose moves aren't known.** An episode has `H` acts and is at a place of `d` numbers. In the world `w` the act after the course `x` leads to `A w · key + noise`, the noise normal of variance `v` in each direction. `key h (u, x)` is the `k` features `phi (h, x, act)`, any known function, at the act that the way `u` takes there; it may go by the whole course so far. `pay` is any known function of the course and the way. The start is drawn from a known law, and may hold draws of the agent's own. All of `A`, `key`, `pay` are bounded. -/
structure Moves (W U : Type*) (E : Type) [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace E] (d k H : ℕ) where
  A : W → Fin d → Fin k → ℝ
  mA : Measurable A
  key : ∀ h, U × Path E d h → Fin k → ℝ
  mkey : ∀ h, Measurable (key h)
  pay : U × Path E d H → ℝ
  mpay : Measurable pay
  start : Measure E
  one : IsProbabilityMeasure start
  v : ℝ≥0
  hv : v ≠ 0
  r : ℝ
  r0 : 0 < r
  hA : ∀ w i j, |A w i j| ≤ r
  K : ℝ
  K0 : 0 < K
  hK : ∀ h q j, |key h q j| ≤ K
  P : ℝ
  P0 : 0 < P
  hP : ∀ q, |pay q| ≤ P

/-- Unknown matrices with entries of at most `r`. -/
abbrev Box (d k : ℕ) (r : ℝ) := {A : Fin d → Fin k → ℝ // ∀ i j, |A i j| ≤ r}

/-- **The plain case.** A fixed start; the act is `act h (u, x)`, by the way `u` and the course `x` so far; the next place is `A phi (h, x, act)` and noise; the pay is a function of the course. `phi`, `act` and `pay` are any that can be measured, `phi` and `pay` bounded. The world is the matrix. -/
noncomputable def plain {U X : Type*} [MeasurableSpace U] [MeasurableSpace X] {d k H : ℕ} {phi : ∀ h, Path Unit d h × X → Fin k → ℝ} (mphi : ∀ h, Measurable (phi h)) {act : ∀ h, U × Path Unit d h → X} (mact : ∀ h, Measurable (act h))
    {pay : Path Unit d H → ℝ} (mpay : Measurable pay) {v : ℝ≥0} (hv : v ≠ 0) {r K P : ℝ} (r0 : 0 < r) (K0 : 0 < K) (hK : ∀ h q j, |phi h q j| ≤ K) (P0 : 0 < P) (hP : ∀ x, |pay x| ≤ P) : Moves (Box d k r) U Unit d k H where
  A := Subtype.val
  mA := measurable_subtypeVal
  key h q := phi h (q.2, act h q)
  mkey h := (mphi h).comp (measurable_snd.prodMk (mact h))
  pay q := pay q.2
  mpay := mpay.comp measurable_snd
  start := Measure.dirac ()
  one := inferInstance
  v := v
  hv := hv
  r := r
  r0 := r0
  hA w := w.2
  K := K
  K0 := K0
  hK h _ := hK h _
  P := P
  P0 := P0
  hP _ := hP _

namespace Moves
variable {W U : Type*} {E : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace E] {d k H : ℕ} (V : Moves W U E d k H)

instance : IsProbabilityMeasure V.start := V.one

/-- Where the act leads in the mean. -/
def mean (h : ℕ) (q : W × U × Path E d h) (i : Fin d) : ℝ := ∑ j, V.A q.1 i j * V.key h q.2 j

lemma A_meas (i : Fin d) (j : Fin k) : Measurable fun w => V.A w i j := (measurable_pi_apply j).comp ((measurable_pi_apply i).comp V.mA)
lemma key_meas (h : ℕ) (j : Fin k) : Measurable fun q => V.key h q j := (measurable_pi_apply j).comp (V.mkey h)

lemma mean_meas (h : ℕ) : Measurable (V.mean h) := Measurable.of_eval fun i => Finset.measurable_sum _ fun j _ => ((V.A_meas i j).comp measurable_fst).mul ((V.key_meas h j).comp measurable_snd)

/-- The most a place can be in the mean. -/
def most : ℝ := k * (V.r * V.K)
lemma most_nonneg : 0 ≤ V.most := mul_nonneg (Nat.cast_nonneg _) (mul_pos V.r0 V.K0).le

lemma mean_le (h : ℕ) (q : W × U × Path E d h) (i : Fin d) : |V.mean h q i| ≤ V.most := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (V.r * V.K) fun j _ => ?_).trans (by simp [most]))
  rw [abs_mul]; exact mul_le_mul (V.hA _ _ _) (V.hK _ _ _) (abs_nonneg _) V.r0.le

section Any
variable {m : ∀ h, W × U × Path E d h → Fin d → ℝ} (mm : ∀ h, Measurable (m h))

/-- What the way `u` is paid in an episode of the world `w`, in the mean, where the acts lead to `m`. -/
noncomputable def value (q : W × U) : ℝ := ∫ x, V.pay (q.2, x) ∂law V.start V.hv mm H q
/-- What the best way of the world is paid. -/
noncomputable def best (w : W) : ℝ := ⨆ u, V.value mm (w, u)

/-- The same, counted from `-P` up. -/
noncomputable def up (q : W × U) : ℝ≥0∞ := ∫⁻ x, ENNReal.ofReal (V.pay (q.2, x) + V.P) ∂law V.start V.hv mm H q

lemma pay_meas (u : U) : Measurable fun x => V.pay (u, x) := V.mpay.comp measurable_prodMk_left

lemma up_le (q : W × U) : V.up mm q ≤ ENNReal.ofReal (2 * V.P) := by
  refine (lintegral_mono fun x => ENNReal.ofReal_le_ofReal (by have := (abs_le.1 (V.hP (q.2, x))).2; linarith : V.pay (q.2, x) + V.P ≤ 2 * V.P)).trans ?_
  rw [lintegral_const, measure_univ, mul_one]

lemma value_up (q : W × U) : V.value mm q = (V.up mm q).toReal - V.P := by
  have i1 : Integrable (fun x => V.pay (q.2, x)) (law V.start V.hv mm H q) := Integrable.of_bound (V.pay_meas q.2).aestronglyMeasurable V.P (Filter.Eventually.of_forall fun x => V.hP _)
  have h := integral_eq_lintegral_of_nonneg_ae (f := fun x => V.pay (q.2, x) + V.P) (μ := law V.start V.hv mm H q) (Filter.Eventually.of_forall fun x => by have := (abs_le.1 (V.hP (q.2, x))).1; simp only [Pi.zero_apply]; linarith) ((V.pay_meas q.2).add_const _).aestronglyMeasurable
  rw [integral_add i1 (integrable_const _), integral_const, probReal_univ, one_smul] at h
  rw [value, up, ← h]; ring

lemma up_meas : Measurable (V.up mm) := by
  have : Measurable fun z : (W × U) × Path E d H => ENNReal.ofReal (V.pay (z.1.2, z.2) + V.P) := ((V.mpay.comp (by fun_prop)).add_const _).ennreal_ofReal
  exact this.lintegral_kernel_prod_right'

lemma value_meas : Measurable (V.value mm) := by
  have : V.value mm = fun q => (V.up mm q).toReal - V.P := funext fun q => V.value_up mm q
  rw [this]; exact (V.up_meas mm).ennreal_toReal.sub_const _

lemma value_le (q : W × U) : |V.value mm q| ≤ V.P := by
  have h1 := ENNReal.toReal_mono ENNReal.ofReal_ne_top (V.up_le mm q)
  rw [ENNReal.toReal_ofReal (by have := V.P0; linarith)] at h1
  have h2 : 0 ≤ (V.up mm q).toReal := ENNReal.toReal_nonneg
  rw [value_up, abs_le]; constructor <;> linarith

lemma value_bdd (w : W) : BddAbove (Set.range fun u => V.value mm (w, u)) := ⟨V.P, by rintro _ ⟨u, rfl⟩; exact (abs_le.1 (V.value_le mm _)).2⟩

/-- **The body**: a way loses what it is paid less than the best way of that world, in the mean, and the episode shows its whole course. -/
noncomputable def body (hb : Measurable (V.best mm)) : Body W U (Path E d H) where
  lack q := ENNReal.ofReal (V.best mm q.1 - V.value mm q)
  meas := ((hb.comp measurable_fst).sub (V.value_meas mm)).ennreal_ofReal
  see := law V.start V.hv mm H
  one := inferInstance

lemma lack_le [Nonempty U] (hb : Measurable (V.best mm)) (q : W × U) : (V.body mm hb).lack q ≤ ENNReal.ofReal (2 * V.P) := by
  refine ENNReal.ofReal_le_ofReal ?_
  have h1 : V.best mm q.1 ≤ V.P := ciSup_le fun u => (abs_le.1 (V.value_le mm _)).2
  have h2 := (abs_le.1 (V.value_le mm q)).1
  linarith

/-- With countably many ways the best pay is measurable, whatever the acts lead to. -/
lemma best_meas_count [Countable U] : Measurable (V.best mm) := Measurable.iSup fun u => (V.value_meas mm).comp (by fun_prop : Measurable fun w : W => (w, u))
end Any

/-! ### Ways that are near -/

lemma exp_line {t D : ℝ} (t0 : 0 ≤ t) (h : t ≤ D) : Real.exp t - 1 ≤ t * Real.exp D := by
  have h1 := Real.add_one_le_exp (-t)
  have h2 : Real.exp (-t) * Real.exp t = 1 := by rw [← Real.exp_add]; simp
  have h3 := mul_le_mul_of_nonneg_right h1 (Real.exp_nonneg t)
  rw [h2] at h3
  have h4 : t * Real.exp t ≤ t * Real.exp D := by gcongr
  linarith

/-- How far apart the next places of two ways can be shown, by how far apart their features are. -/
noncomputable def slope (θ : ℝ) : ℝ := d * V.r ^ 2 * (2 * (k * V.K)) / V.v * Real.exp (d * V.r ^ 2 * (2 * (k * V.K)) / V.v * (2 * (k * V.K))) / (2 * θ)

lemma step_near {θ : ℝ} (θ0 : 0 < θ) (h : ℕ) (w : W) (u u' : U) (x : Path E d h) :
    θ / 2 + (Real.exp (∑ i, (V.mean h (w, u', x) i - V.mean h (w, u, x) i) ^ 2 / V.v) - 1) / (2 * θ) ≤ θ / 2 + V.slope θ * ∑ j, |V.key h (u, x) j - V.key h (u', x) j| := by
  have v0 : (0 : ℝ) < V.v := by exact_mod_cast pos_iff_ne_zero.2 V.hv
  have r0 := V.r0
  have K0 := V.K0
  set S := ∑ j, |V.key h (u, x) j - V.key h (u', x) j| with hS
  have S0 : 0 ≤ S := sum_nonneg fun _ _ => abs_nonneg _
  have S1 : S ≤ 2 * (k * V.K) := by
    refine (sum_le_card_nsmul _ _ (2 * V.K) fun j _ => ?_).trans (le_of_eq (by simp; ring))
    have h1 := abs_le.1 (V.hK h (u, x) j)
    have h2 := abs_le.1 (V.hK h (u', x) j)
    rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  set c := d * V.r ^ 2 * (2 * (k * V.K)) / V.v with hc
  have c0 : 0 ≤ c := by positivity
  have t1 : ∑ i, (V.mean h (w, u', x) i - V.mean h (w, u, x) i) ^ 2 / V.v ≤ c * S := by
    calc _ ≤ ∑ i : Fin d, (V.r * S) ^ 2 / V.v := sum_le_sum fun i _ => by
          refine div_le_div_of_nonneg_right ?_ v0.le
          have : |V.mean h (w, u', x) i - V.mean h (w, u, x) i| ≤ V.r * S := by
            rw [mean, mean, ← sum_sub_distrib, hS, mul_sum]
            refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
            rw [← mul_sub, abs_mul, abs_sub_comm (V.key h (u', x) j)]; gcongr; exact V.hA w i j
          exact sq_le_sq' (abs_le.1 this).1 (abs_le.1 this).2
      _ = d * V.r ^ 2 / V.v * (S * S) := by simp; ring
      _ ≤ d * V.r ^ 2 / V.v * ((2 * (k * V.K)) * S) := by gcongr
      _ = _ := by rw [hc]; ring
  have t0 : 0 ≤ ∑ i, (V.mean h (w, u', x) i - V.mean h (w, u, x) i) ^ 2 / V.v := sum_nonneg fun _ _ => by positivity
  have t2 := exp_line t0 (t1.trans (mul_le_mul_of_nonneg_left S1 c0))
  have t3 := t2.trans (mul_le_mul_of_nonneg_right t1 (Real.exp_nonneg _))
  rw [slope, ← hc]
  have t4 := div_le_div_of_nonneg_right t3 (by positivity : 0 ≤ 2 * θ)
  have e : c * S * Real.exp (c * (2 * (k * V.K))) / (2 * θ) = c * Real.exp (c * (2 * (k * V.K))) / (2 * θ) * S := by ring
  linarith

/-- What stands for all ways: the courses they bring, and what they are paid, are as near as one likes, in every world. -/
theorem ways_near [Nonempty U] [MeasurableSpace.CountablyGenerated E] {τ : ℝ} (τ0 : 0 < τ) : ∃ (way : ℕ → U) (near : U → ℕ), Measurable near ∧ ∀ w u,
    (∀ F : Path E d H → ℝ≥0∞, Measurable F → ∀ K, (∀ x, F x ≤ K) → ∫⁻ x, F x ∂law V.start V.hv V.mean_meas H (w, way (near u)) ≤ ∫⁻ x, F x ∂law V.start V.hv V.mean_meas H (w, u) + K * ENNReal.ofReal τ) ∧
    V.value V.mean_meas (w, u) ≤ V.value V.mean_meas (w, way (near u)) + (2 * V.P + 1) * τ := by
  have P0 := V.P0
  set c := much d V.v V.most with hc
  have ct : c ≠ ⊤ := much_top _ _ _
  set G := ∑ j ∈ range H, c ^ j with hG
  have Gt : G ≠ ⊤ := by rw [hG]; exact ENNReal.sum_ne_top.2 fun j _ => by finiteness
  set g := G.toReal with hg
  have g0 : 0 ≤ g := ENNReal.toReal_nonneg
  have Gg : G = ENNReal.ofReal g := (ENNReal.ofReal_toReal Gt).symm
  set θ := τ / (g + 1) with hθ
  have θ0 : 0 < θ := by positivity
  set C := V.slope θ with hC
  have C0 : 0 ≤ C := by rw [hC, slope]; have := V.K0; have := V.r0; positivity
  set e := (c ^ H).toReal with he
  have e0 : 0 ≤ e := ENNReal.toReal_nonneg
  have ce : c ^ H = ENNReal.ofReal e := (ENNReal.ofReal_toReal (by finiteness)).symm
  set σ := min (τ / (2 * (g * (C * k) + 1))) (τ / (e + 1)) with hσ
  have σ0 : 0 < σ := by positivity
  let len : (Fin H × Fin k) ⊕ Unit → ℕ := Sum.elim (fun p => p.1) fun _ => H
  let f : ∀ j, U × Path E d (len j) → ℝ := fun j => match j with
    | Sum.inl p => fun q => V.key p.1 q p.2
    | Sum.inr _ => V.pay
  obtain ⟨way, near, mn, hn⟩ := net (X := fun j => Path E d (len j)) (fun j => noise (d := d) V.start (2 * V.v) (len j)) (g := f) (by
      rintro (p | _)
      · exact V.key_meas _ _
      · exact V.mpay) (b := V.K + V.P) (by
      have := V.K0
      rintro (p | _) q
      · exact (V.hK _ q p.2).trans (by linarith)
      · exact (V.hP q).trans (by linarith)) (τ := ENNReal.ofReal σ) (ENNReal.ofReal_pos.2 σ0)
  refine ⟨way, near, mn, fun w u => ?_⟩
  set u' := way (near u) with hu'
  have dk : ∀ h < H, ∀ j, ∫⁻ x, ‖V.key h (u, x) j - V.key h (u', x) j‖ₑ ∂noise (d := d) V.start (2 * V.v) h ≤ ENNReal.ofReal σ := fun h hh j => (hn u (Sum.inl (⟨h, hh⟩, j))).le
  have dp : ∫⁻ x, ‖V.pay (u, x) - V.pay (u', x)‖ₑ ∂noise (d := d) V.start (2 * V.v) H ≤ ENNReal.ofReal σ := (hn u (Sum.inr ())).le
  let q : ∀ h, Path E d h → ℝ≥0∞ := fun h x => ENNReal.ofReal (θ / 2) + ENNReal.ofReal C * ∑ j, ‖V.key h (u, x) j - V.key h (u', x) j‖ₑ
  have mk : ∀ h u j, Measurable fun x : Path E d h => V.key h (u, x) j := fun h u j => (V.key_meas h j).comp measurable_prodMk_left
  have mj : ∀ h j, Measurable fun x : Path E d h => ‖V.key h (u, x) j - V.key h (u', x) j‖ₑ := fun h j => ((mk h u j).sub (mk h u' j)).eNorm
  have mq : ∀ h, Measurable (q h) := fun h => measurable_const.add ((Finset.measurable_sum _ fun j _ => mj h j).const_mul _)
  have qe : ∀ h x, q h x = ENNReal.ofReal (θ / 2 + C * ∑ j, |V.key h (u, x) j - V.key h (u', x) j|) := fun h x => by
    rw [ENNReal.ofReal_add (by positivity) (mul_nonneg C0 (sum_nonneg fun _ _ => abs_nonneg _)), ENNReal.ofReal_mul C0, ENNReal.ofReal_sum_of_nonneg fun _ _ => abs_nonneg _]
    simp only [q, Real.eNorm_eq_ofReal_abs]
  have small : ∑ j ∈ range H, c ^ j * ∫⁻ x, q j x ∂noise V.start (2 * V.v) j ≤ ENNReal.ofReal τ := by
    have each : ∀ h < H, ∫⁻ x, q h x ∂noise V.start (2 * V.v) h ≤ ENNReal.ofReal (θ / 2 + C * (k * σ)) := fun h hh => by
      simp only [q]
      rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, lintegral_const_mul _ (Finset.measurable_sum _ fun j _ => mj h j), lintegral_finsetSum _ fun j _ => mj h j,
        ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul C0]
      gcongr
      refine (sum_le_card_nsmul _ _ _ fun j _ => dk h hh j).trans (le_of_eq ?_)
      rw [card_univ, Fintype.card_fin, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
    calc _ ≤ ∑ j ∈ range H, c ^ j * ENNReal.ofReal (θ / 2 + C * (k * σ)) := sum_le_sum fun j hj => mul_le_mul_right (each j (mem_range.1 hj)) _
      _ = ENNReal.ofReal (g * (θ / 2 + C * (k * σ))) := by rw [← sum_mul, ← hG, Gg, ENNReal.ofReal_mul g0]
      _ ≤ _ := by
          refine ENNReal.ofReal_le_ofReal ?_
          have a1 : g * (θ / 2) ≤ τ / 2 := by
            have : (g + 1) * θ = τ := by rw [hθ]; field_simp
            nlinarith
          have a2 : (g * (C * k)) * σ ≤ τ / 2 := by
            have h1 : 0 ≤ g * (C * k) := by positivity
            have h2 : (g * (C * k) + 1) * (τ / (2 * (g * (C * k) + 1))) = τ / 2 := by field_simp
            calc _ ≤ (g * (C * k) + 1) * (τ / (2 * (g * (C * k) + 1))) := mul_le_mul (by linarith) (min_le_left _ _) σ0.le (by positivity)
              _ = _ := h2
          linarith
  have go : ∀ F : Path E d H → ℝ≥0∞, Measurable F → ∀ K, (∀ x, F x ≤ K) → ∫⁻ x, F x ∂law V.start V.hv V.mean_meas H (w, u') ≤ ∫⁻ x, F x ∂law V.start V.hv V.mean_meas H (w, u) + K * ENNReal.ofReal τ := fun F hF K hK =>
    (law_near (hv := V.hv) (mm := V.mean_meas) V.mean_le w u u' mq (fun h x F hF K hK => by
      rw [qe]
      refine (kick_near V.hv (V.mean h (w, u', x)) (V.mean h (w, u, x)) θ0 hF hK).trans ?_
      exact add_le_add le_rfl (mul_le_mul_right (ENNReal.ofReal_le_ofReal (V.step_near θ0 h w u u' x)) _)) H F hF K hK).trans (by gcongr)
  have back : ∀ F : Path E d H → ℝ≥0∞, Measurable F → ∀ K, (∀ x, F x ≤ K) → ∫⁻ x, F x ∂law V.start V.hv V.mean_meas H (w, u) ≤ ∫⁻ x, F x ∂law V.start V.hv V.mean_meas H (w, u') + K * ENNReal.ofReal τ := fun F hF K hK =>
    (law_near (hv := V.hv) (mm := V.mean_meas) V.mean_le w u' u mq (fun h x F hF K hK => by
      rw [qe]
      refine (kick_near V.hv (V.mean h (w, u, x)) (V.mean h (w, u', x)) θ0 hF hK).trans ?_
      have := V.step_near θ0 h w u' u x
      simp only [abs_sub_comm (V.key h (u', x) _)] at this
      exact add_le_add le_rfl (mul_le_mul_right (ENNReal.ofReal_le_ofReal this) _)) H F hF K hK).trans (by gcongr)
  refine ⟨go, ?_⟩
  have mF : Measurable fun x => ENNReal.ofReal (V.pay (u', x) + V.P) := ((V.pay_meas u').add_const _).ennreal_ofReal
  have mD : Measurable fun x => ‖V.pay (u, x) - V.pay (u', x)‖ₑ := ((V.pay_meas u).sub (V.pay_meas u')).eNorm
  have h1 : V.up V.mean_meas (w, u) ≤ V.up V.mean_meas (w, u') + ENNReal.ofReal ((2 * V.P + 1) * τ) := by
    calc _ ≤ ∫⁻ x, (ENNReal.ofReal (V.pay (u', x) + V.P) + ‖V.pay (u, x) - V.pay (u', x)‖ₑ) ∂law V.start V.hv V.mean_meas H (w, u) := lintegral_mono fun x => by
          rw [Real.eNorm_eq_ofReal_abs]
          refine (ENNReal.ofReal_le_ofReal ?_).trans ENNReal.ofReal_add_le
          have := le_abs_self (V.pay (u, x) - V.pay (u', x))
          change V.pay (u, x) + V.P ≤ _
          linarith
      _ = ∫⁻ x, ENNReal.ofReal (V.pay (u', x) + V.P) ∂law V.start V.hv V.mean_meas H (w, u) + ∫⁻ x, ‖V.pay (u, x) - V.pay (u', x)‖ₑ ∂law V.start V.hv V.mean_meas H (w, u) := lintegral_add_left mF _
      _ ≤ (V.up V.mean_meas (w, u') + ENNReal.ofReal (2 * V.P) * ENNReal.ofReal τ) + ENNReal.ofReal e * ENNReal.ofReal σ := by
          refine add_le_add (back _ mF _ fun x => ENNReal.ofReal_le_ofReal ?_) ((law_wide V.mean_le H w u mD).trans ?_)
          · have := (abs_le.1 (V.hP (u', x))).2; linarith
          · rw [← ce]; gcongr
      _ ≤ _ := by
          rw [add_assoc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul e0, ← ENNReal.ofReal_add (by positivity) (by positivity)]
          gcongr
          have : e * σ ≤ τ := by
            calc _ ≤ (e + 1) * (τ / (e + 1)) := mul_le_mul (by linarith) (min_le_right _ _) σ0.le (by positivity)
              _ = τ := by field_simp
          linarith
  have h2 := ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨((V.up_le _ _).trans_lt ENNReal.ofReal_lt_top).ne, ENNReal.ofReal_ne_top⟩) h1
  rw [ENNReal.toReal_add ((V.up_le _ _).trans_lt ENNReal.ofReal_lt_top).ne ENNReal.ofReal_ne_top, ENNReal.toReal_ofReal (by positivity)] at h2
  rw [value_up, value_up]; linarith

/-- **The best pay of a world is measurable, for any ways whatever.** -/
lemma best_meas [Nonempty U] [MeasurableSpace.CountablyGenerated E] : Measurable (V.best V.mean_meas) := by
  have P0 := V.P0
  have h : ∀ n : ℕ, ∃ (way : ℕ → U) (near : U → ℕ), ∀ w u, V.value V.mean_meas (w, u) ≤ V.value V.mean_meas (w, way (near u)) + (2 * V.P + 1) * (1 / ((n : ℝ) + 1)) := fun n => by
    obtain ⟨way, near, -, h⟩ := V.ways_near (τ := 1 / ((n : ℝ) + 1)) (by positivity)
    exact ⟨way, near, fun w u => (h w u).2⟩
  choose way near hn using h
  have e : V.best V.mean_meas = fun w => ⨆ p : ℕ × ℕ, V.value V.mean_meas (w, way p.1 p.2) := by
    funext w
    have bd : BddAbove (Set.range fun p : ℕ × ℕ => V.value V.mean_meas (w, way p.1 p.2)) := ⟨V.P, by rintro _ ⟨p, rfl⟩; exact (abs_le.1 (V.value_le _ _)).2⟩
    refine le_antisymm (ciSup_le fun u => le_of_forall_pos_le_add fun ε ε0 => ?_) (ciSup_le fun p => le_ciSup (V.value_bdd V.mean_meas w) _)
    obtain ⟨n, hn'⟩ := exists_nat_one_div_lt (div_pos ε0 (by positivity : 0 < 2 * V.P + 1))
    refine (hn n w u).trans (add_le_add (le_ciSup bd (n, near n u)) ?_)
    have := (lt_div_iff₀ (by positivity : 0 < 2 * V.P + 1)).1 hn'
    linarith
  rw [e]
  exact Measurable.iSup fun p => (V.value_meas _).comp (by fun_prop : Measurable fun w : W => (w, way p.1 p.2))

/-! ### The numbers -/

/-- The sums over an episode of place times feature. -/
def cross : ∀ h, U × Path E d h → Fin d → Fin k → ℝ
  | 0, _, _, _ => 0
  | h + 1, q, i, j => cross h (q.1, q.2.1) i j + q.2.2 i * V.key h (q.1, q.2.1) j

/-- The sums over an episode of feature times feature. The directions of the place don't come into it. -/
def gram : ∀ h, U × Path E d h → Fin k → Fin k → ℝ
  | 0, _, _, _ => 0
  | h + 1, q, j, j' => gram h (q.1, q.2.1) j j' + V.key h (q.1, q.2.1) j * V.key h (q.1, q.2.1) j'

/-- `Aᵀ A`. -/
def square (w : W) (j j' : Fin k) : ℝ := ∑ i, V.A w i j * V.A w i j'

lemma cross_meas (i : Fin d) (j : Fin k) : ∀ h, Measurable fun q : U × Path E d h => V.cross h q i j
  | 0 => measurable_const
  | h + 1 => by
    have h1 : Measurable fun q : U × (Path E d h × (Fin d → ℝ)) => (q.1, q.2.1) := by fun_prop
    exact ((cross_meas i j h).comp h1).add ((by fun_prop : Measurable fun q : U × (Path E d h × (Fin d → ℝ)) => q.2.2 i).mul ((V.key_meas h j).comp h1))

lemma gram_meas (j j' : Fin k) : ∀ h, Measurable fun q : U × Path E d h => V.gram h q j j'
  | 0 => measurable_const
  | h + 1 => by
    have h1 : Measurable fun q : U × (Path E d h × (Fin d → ℝ)) => (q.1, q.2.1) := by fun_prop
    exact ((gram_meas j j' h).comp h1).add (((V.key_meas h j).comp h1).mul ((V.key_meas h j').comp h1))

lemma square_meas (j j' : Fin k) : Measurable fun w => V.square w j j' := Finset.measurable_sum _ fun i _ => (V.A_meas i j).mul (V.A_meas i j')

/-- **What a course says of the world** is in these sums, and in nothing else of it. -/
theorem odds_sums (w : W) (u : U) : ∀ h (x : Path E d h), odds V.v V.mean h (w, u, x) = (∑ i, ∑ j, V.A w i j * V.cross h (u, x) i j - (∑ j, ∑ j', V.square w j j' * V.gram h (u, x) j j') / 2) / V.v
  | 0, x => by simp [odds, cross, gram]
  | h + 1, x => by
    have ih := odds_sums w u h x.1
    change odds V.v V.mean h (w, u, x.1) + tilt V.v (V.mean h (w, u, x.1)) x.2 = _
    rw [ih, tilt, ← sum_div, ← add_div]
    congr 1
    have e1 : ∑ i, ∑ j, V.A w i j * V.cross (h + 1) (u, x) i j = ∑ i, ∑ j, V.A w i j * V.cross h (u, x.1) i j + ∑ i, V.mean h (w, u, x.1) i * x.2 i := by
      rw [← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      rw [mean, sum_mul, ← sum_add_distrib]
      exact sum_congr rfl fun j _ => by simp only [cross]; ring
    have e2 : ∑ j, ∑ j', V.square w j j' * V.gram (h + 1) (u, x) j j' = ∑ j, ∑ j', V.square w j j' * V.gram h (u, x.1) j j' + ∑ i, V.mean h (w, u, x.1) i ^ 2 := by
      have e3 : ∑ i, V.mean h (w, u, x.1) i ^ 2 = ∑ j, ∑ j', V.square w j j' * (V.key h (u, x.1) j * V.key h (u, x.1) j') := by
        calc _ = ∑ i, ∑ j, ∑ j', V.A w i j * V.A w i j' * (V.key h (u, x.1) j * V.key h (u, x.1) j') := sum_congr rfl fun i _ => by
              rw [mean, sq, sum_mul_sum]
              exact sum_congr rfl fun j _ => sum_congr rfl fun j' _ => by ring
          _ = ∑ j, ∑ i, ∑ j', V.A w i j * V.A w i j' * (V.key h (u, x.1) j * V.key h (u, x.1) j') := sum_comm
          _ = _ := sum_congr rfl fun j _ => by
              rw [sum_comm]
              exact sum_congr rfl fun j' _ => by rw [square, sum_mul]
      rw [e3, ← sum_add_distrib]
      refine sum_congr rfl fun j _ => ?_
      rw [← sum_add_distrib]
      exact sum_congr rfl fun j' _ => by simp only [gram]; ring
    rw [e1, e2, sum_sub_distrib, ← sum_div]; ring

/-- One number for each place and feature, and one for each two features, whichever comes first: `d k + k (k + 1) / 2`. -/
abbrev Sums (d k : ℕ) := (Fin d × Fin k) ⊕ Sym2 (Fin k)

lemma sums_count (d k : ℕ) : Fintype.card (Sums d k) = d * k + k * (k + 1) / 2 := by
  have h : Fintype.card (Sym2 (Fin k)) = (Fintype.card (Fin k) + 1).choose 2 := Finset.card_sym2 _
  rw [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, h, Fintype.card_fin, Nat.choose_two_right, Nat.add_sub_cancel, mul_comm (k + 1)]

lemma square_comm (w : W) (j j' : Fin k) : V.square w j j' = V.square w j' j := sum_congr rfl fun _ _ => mul_comm _ _

/-- What the world has to do with each number, at most one. -/
noncomputable def side (d k : ℕ) (r : ℝ) (A : W → Fin d → Fin k → ℝ) (sq : W → Sym2 (Fin k) → ℝ) : Sums d k → W → ℝ :=
  Sum.elim (fun p w => A w p.1 p.2 / r) fun z w => sq w z / ((d + 1) * r ^ 2)

def pair (w : W) : Sym2 (Fin k) → ℝ := Sym2.lift ⟨V.square w, V.square_comm w⟩

lemma pair_meas (z : Sym2 (Fin k)) : Measurable fun w => V.pair w z := by
  induction z with | _ j j' => exact V.square_meas j j'

lemma side_meas (i : Sums d k) : Measurable (side d k V.r V.A V.pair i) := by
  rcases i with p | z
  · exact (V.A_meas _ _).div_const _
  · exact (V.pair_meas z).div_const _

lemma side_le (i : Sums d k) (w : W) : |side d k V.r V.A V.pair i w| ≤ 1 := by
  have r0 := V.r0
  rcases i with p | z
  · change |V.A w p.1 p.2 / V.r| ≤ 1
    rw [abs_div, abs_of_pos r0, div_le_one r0]; exact V.hA _ _ _
  · induction z with | _ j j' =>
    change |V.square w j j' / ((d + 1) * V.r ^ 2)| ≤ 1
    rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < (d + 1) * V.r ^ 2), div_le_one (by positivity)]
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (V.r ^ 2) fun i _ => ?_).trans ?_)
    · rw [abs_mul, sq]; exact mul_le_mul (V.hA _ _ _) (V.hA _ _ _) (abs_nonneg _) r0.le
    · rw [card_univ, Fintype.card_fin, nsmul_eq_mul]; nlinarith [sq_nonneg V.r]

/-- What an episode adds to each number. -/
noncomputable def adds : Sums d k → U → Path E d H → ℝ :=
  Sum.elim (fun p u x => V.r / V.v * V.cross H (u, x) p.1 p.2) fun z u x => -((d + 1) * V.r ^ 2 / (2 * V.v)) * ∑ p : Fin k × Fin k with s(p.1, p.2) = z, V.gram H (u, x) p.1 p.2

lemma adds_meas (i : Sums d k) (u : U) : Measurable (V.adds i u) := by
  rcases i with p | z
  · exact ((V.cross_meas p.1 p.2 H).comp measurable_prodMk_left).const_mul _
  · exact (Finset.measurable_sum _ fun p _ => (V.gram_meas p.1 p.2 H).comp measurable_prodMk_left).const_mul _

lemma odds_adds (w : W) (u : U) (x : Path E d H) : odds V.v V.mean H (w, u, x) = ∑ i, side d k V.r V.A V.pair i w * V.adds i u x := by
  have r0 := V.r0
  have v0 : (0 : ℝ) < V.v := by exact_mod_cast pos_iff_ne_zero.2 V.hv
  rw [odds_sums, Fintype.sum_sum_type, Fintype.sum_prod_type]
  have e1 : ∀ i j, side d k V.r V.A V.pair (Sum.inl (i, j)) w * V.adds (Sum.inl (i, j)) u x = V.A w i j * V.cross H (u, x) i j / V.v := fun i j => by
    simp only [side, adds, Sum.elim_inl]; field_simp
  have e2 : ∀ z, side d k V.r V.A V.pair (Sum.inr z) w * V.adds (Sum.inr z) u x = -(∑ p : Fin k × Fin k with s(p.1, p.2) = z, V.square w p.1 p.2 * V.gram H (u, x) p.1 p.2) / (2 * V.v) := fun z => by
    have : ∑ p : Fin k × Fin k with s(p.1, p.2) = z, V.square w p.1 p.2 * V.gram H (u, x) p.1 p.2 = V.pair w z * ∑ p : Fin k × Fin k with s(p.1, p.2) = z, V.gram H (u, x) p.1 p.2 := by
      rw [mul_sum]
      refine sum_congr rfl fun p hp => ?_
      rw [← (mem_filter.1 hp).2]; rfl
    rw [this]
    simp only [side, adds, Sum.elim_inr]; field_simp
  simp only [e1, e2]
  rw [← sum_div (f := fun z => -(∑ p : Fin k × Fin k with s(p.1, p.2) = z, V.square w p.1 p.2 * V.gram H (u, x) p.1 p.2)), sum_neg_distrib,
    sum_fiberwise (g := fun p : Fin k × Fin k => s(p.1, p.2)) (f := fun p => V.square w p.1 p.2 * V.gram H (u, x) p.1 p.2), Fintype.sum_prod_type]
  simp only [← sum_div]
  field_simp; ring

lemma cross_le {R : ℝ} (R0 : 0 ≤ R) (u : U) (i : Fin d) (j : Fin k) : ∀ h (x : Path E d h), x ∉ wild E d R h → |V.cross h (u, x) i j| ≤ h * (R * V.K)
  | 0, x, _ => by simp [cross]
  | h + 1, x, hx => by
    have a1 : x.1 ∉ wild E d R h := fun a => hx (Or.inl a)
    have a2 : |x.2 i| ≤ R := not_lt.1 fun a => hx (Or.inr ⟨i, a⟩)
    refine (abs_add_le _ _).trans ((add_le_add (cross_le R0 u i j h x.1 a1) ?_).trans (le_of_eq (by push_cast; ring : (h : ℝ) * (R * V.K) + R * V.K = _)))
    rw [abs_mul]; exact mul_le_mul a2 (V.hK _ _ _) (abs_nonneg _) R0

lemma gram_le (u : U) (j j' : Fin k) : ∀ h (x : Path E d h), |V.gram h (u, x) j j'| ≤ h * V.K ^ 2
  | 0, x => by simp [gram]
  | h + 1, x => by
    refine (abs_add_le _ _).trans ((add_le_add (gram_le u j j' h x.1) ?_).trans (le_of_eq (by push_cast; ring : (h : ℝ) * V.K ^ 2 + V.K ^ 2 = _)))
    rw [abs_mul, sq]; exact mul_le_mul (V.hK _ _ _) (V.hK _ _ _) (abs_nonneg _) V.K0.le

/-- The most an episode adds to a number, if no place is beyond `R`. -/
noncomputable def step (R : ℝ) : ℝ := H * (V.r * V.K * R + (d + 1) * (V.r * V.K) ^ 2) / V.v

lemma step_nonneg {R : ℝ} (R0 : 0 ≤ R) : 0 ≤ V.step R := by have := V.r0; have := V.K0; unfold step; positivity

lemma two_most (z : Sym2 (Fin k)) : (univ.filter fun p : Fin k × Fin k => s(p.1, p.2) = z).card ≤ 2 := by
  induction z with | _ a b =>
  refine (card_le_card (t := {(a, b), (b, a)}) fun p hp => ?_).trans card_le_two
  rcases Sym2.eq_iff.1 (mem_filter.1 hp).2 with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact mem_insert.2 (Or.inl (Prod.ext h1 h2))
  · exact mem_insert.2 (Or.inr (mem_singleton.2 (Prod.ext h1 h2)))

lemma adds_le {R : ℝ} (R0 : 0 ≤ R) (i : Sums d k) (u : U) {x : Path E d H} (hx : x ∉ wild E d R H) : |V.adds i u x| ≤ V.step R := by
  have r0 := V.r0
  have K0 := V.K0
  have v0 : (0 : ℝ) < V.v := by exact_mod_cast pos_iff_ne_zero.2 V.hv
  rcases i with p | z
  · have h := V.cross_le R0 u p.1 p.2 H x hx
    simp only [adds, Sum.elim_inl]
    rw [abs_mul, abs_of_pos (by positivity)]
    calc _ ≤ V.r / V.v * (H * (R * V.K)) := by gcongr
      _ = H * (V.r * V.K * R) / V.v := by ring
      _ ≤ _ := by unfold step; gcongr; exact le_add_of_nonneg_right (by positivity)
  · simp only [adds, Sum.elim_inr]
    rw [abs_mul, abs_neg, abs_of_pos (by positivity)]
    have h : |∑ p : Fin k × Fin k with s(p.1, p.2) = z, V.gram H (u, x) p.1 p.2| ≤ 2 * (H * V.K ^ 2) := by
      refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ _ fun p _ => V.gram_le u p.1 p.2 H x).trans ?_)
      rw [nsmul_eq_mul]; gcongr; exact_mod_cast two_most z
    calc _ ≤ (d + 1) * V.r ^ 2 / (2 * V.v) * (2 * (H * V.K ^ 2)) := by gcongr
      _ = H * ((d + 1) * (V.r * V.K) ^ 2) / V.v := by field_simp
      _ ≤ _ := by unfold step; gcongr; exact le_add_of_nonneg_left (by positivity)

/-! ### So many numbers are enough -/

/-- How far a place is let, over `N` episodes: `k r K + √(6 v log N)`. -/
noncomputable def far (N : ℕ) : ℝ := V.most + √(6 * V.v * Real.log N)

/-- How large the whole numbers are: `N (⌈p N step⌉ + 1)`, `p = d k + k (k + 1) / 2 + 1`, and `step` of the order of `H far / v`. -/
noncomputable def size (N : ℕ) : ℕ := N * (⌈(Fintype.card (Sums d k) + 1 : ℕ) * N * V.step (V.far N)⌉₊ + 1)

/-- **The states**: `d k + k (k + 1) / 2` whole numbers, from `-size` to `size`. -/
abbrev Few (N : ℕ) := Sums d k → Grid (V.size N)

lemma few_count (N : ℕ) : Nat.card (V.Few N) = (2 * V.size N + 1) ^ (d * k + k * (k + 1) / 2) := by rw [grid_card, sums_count]

/-- Written out: they grow as `N²`, `H` and `1 / v`, but for the root of a log. -/
lemma size_le (N : ℕ) : (V.size N : ℝ) ≤ N * ((d * k + k * (k + 1) / 2 + 1) * N * (H * (V.r * V.K * (k * (V.r * V.K) + √(6 * V.v * Real.log N)) + (d + 1) * (V.r * V.K) ^ 2) / V.v) + 2) := by
  have f0 : 0 ≤ V.far N := V.most_nonneg.trans (le_add_of_nonneg_right (Real.sqrt_nonneg _))
  have e : ((Fintype.card (Sums d k) + 1 : ℕ) : ℝ) ≤ d * k + k * (k + 1) / 2 + 1 := by
    rw [sums_count]; push_cast
    have : ((k * (k + 1) / 2 : ℕ) : ℝ) ≤ ((k * (k + 1) : ℕ) : ℝ) / 2 := Nat.cast_div_le
    push_cast at this; linarith
  have s0 := V.step_nonneg f0
  have h := (Nat.ceil_lt_add_one (by positivity : 0 ≤ ((Fintype.card (Sums d k) + 1 : ℕ) : ℝ) * N * V.step (V.far N))).le
  have h2 : ((Fintype.card (Sums d k) + 1 : ℕ) : ℝ) * N * V.step (V.far N) ≤ (d * k + k * (k + 1) / 2 + 1) * N * V.step (V.far N) := by gcongr
  rw [size, Nat.cast_mul, Nat.cast_add, Nat.cast_one]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  change _ ≤ (d * k + k * (k + 1) / 2 + 1) * N * V.step (V.far N) + 2
  linarith

/-- With nothing noted. -/
noncomputable def nought (N : ℕ) : V.Few N := zero _

lemma far_most (N : ℕ) : V.most ≤ V.far N := le_add_of_nonneg_right (Real.sqrt_nonneg _)

/-- Few episodes come beyond `far`: over all, a chance of `2 H d / N²`. -/
lemma far_rare {N : ℕ} (hN : 0 < N) (w : W) (u : U) : law V.start V.hv V.mean_meas H (w, u) (wild E d (V.far N) H) ≤ ENNReal.ofReal (2 * (H * d) / (N : ℝ) ^ 3) := by
  have v0 : (0 : ℝ) < V.v := by exact_mod_cast pos_iff_ne_zero.2 V.hv
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have l0 : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  refine (wild_rare V.mean_le (V.far_most N) H w u).trans (le_of_eq ?_)
  have e : Real.exp (-(V.far N - V.most) ^ 2 / (2 * V.v)) = ((N : ℝ) ^ 3)⁻¹ := by
    rw [far, add_sub_cancel_left, Real.sq_sqrt (by positivity), show -(6 * V.v * Real.log N) / (2 * V.v) = -((3 : ℕ) * Real.log N) by push_cast; field_simp; ring, Real.exp_neg, Real.exp_natCast_mul, Real.exp_log N0]
  rw [e, ← ENNReal.ofReal_natCast d, ← ENNReal.ofReal_natCast H, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  congr 1; ring

section Enough
variable {π : Measure W} [IsProbabilityMeasure π]

/-- The states against the best by the record's odds, for countably many ways and whatever they lose. -/
lemma states_count {D : Type*} [MeasurableSpace D] [Countable D] [Nonempty D] [MeasurableSingletonClass D] {way : D → U} (mw : Measurable way) {B : Body W D (Path E d H)} (hs : ∀ w x, B.see (w, x) = law V.start V.hv V.mean_meas H (w, way x))
    (hM : ∀ q, B.lack q ≤ ENNReal.ofReal (2 * V.P)) {N : ℕ} (hN : 0 < N) :
    ∃ act wr, loses B (blank π (V.nought N)) act wr N ≤ ENNReal.ofReal (Real.exp 1) * (ahead B π (noise V.start V.v H) (fun q => ex (odds V.v V.mean H (q.1, way q.2.1, q.2.2))) N (fun _ => 1) + ENNReal.ofReal ((4 * H * d + 1 / 2) * V.P / N)) := by
  have P0 := V.P0
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set p : ℝ := ((Fintype.card (Sums d k) + 1 : ℕ) : ℝ) with hp
  have p0 : 0 < p := by rw [hp]; positivity
  have f0 : 0 ≤ V.far N := V.most_nonneg.trans (V.far_most N)
  obtain ⟨act, wr, h⟩ := numbers_any (B := B) (π := π) (ρ := noise V.start V.v H) (lik := fun q => ex (odds V.v V.mean H (q.1, way q.2.1, q.2.2)))
    (ex_meas.comp ((odds_meas V.mean_meas H).comp (by fun_prop))) (fun w x => by rw [hs]; exact law_density H w (way x)) N (φ := side d k V.r V.A V.pair) V.side_meas V.side_le (T := fun i x => V.adds i (way x)) (fun i x => V.adds_meas i (way x))
    (g := fun _ _ => 1) (fun _ _ => ENNReal.one_ne_top) (fun w x o => by rw [one_mul, V.odds_adds]; rfl) (fun _ => wild E d (V.far N) H) (fun _ => wild_meas _ _) (η := ENNReal.ofReal (V.P / (2 * N ^ 2))) (ENNReal.ofReal_pos.2 (by positivity)).ne'
    (fun w x => by rw [hs]; exact V.far_rare hN w (way x)) hM (R := V.step (V.far N)) (δ := 1 / (p * N)) (by positivity) (fun i x o ho => V.adds_le f0 i (way x) ho) (q := ⌈p * N * V.step (V.far N)⌉₊ + 1) (by
      have := Nat.le_ceil (p * N * V.step (V.far N))
      have e : V.step (V.far N) / (1 / (p * N)) = p * N * V.step (V.far N) := by field_simp
      rw [e]; push_cast; linarith)
  refine ⟨act, wr, h.trans (mul_le_mul' (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)) (add_le_add le_rfl (le_of_eq ?_)))⟩
  · have e : (N : ℝ) * (Fintype.card (Sums d k) * (1 / (p * N))) = Fintype.card (Sums d k) / p := by field_simp
    rw [e, div_le_one p0, hp]; push_cast; linarith
  · rw [← ENNReal.ofReal_natCast N, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    congr 1; field_simp; ring

/-- The body, its moves as `mean` says: what is known of it is `A w · key`, exactly. -/
noncomputable abbrev exact [Nonempty U] [MeasurableSpace.CountablyGenerated E] : Body W U (Path E d H) := V.body V.mean_meas V.best_meas

/-- **For unknown moves `d k + k (k + 1) / 2` whole numbers are enough**, for ANY set of ways, any features, any prior: some agent on them loses no more than `e` times what the best agent with the whole record loses, and `(4 H d + 1) P / N`. -/
theorem moves_enough [Nonempty U] [MeasurableSpace.CountablyGenerated E] {N : ℕ} (hN : 0 < N) :
    ∃ act wr, loses V.exact (blank π (V.nought N)) act wr N ≤ ENNReal.ofReal (Real.exp 1) * (full V.exact N (blank π (V.nought N)) + ENNReal.ofReal ((4 * H * d + 1) * V.P / N)) := by
  have P0 := V.P0
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set τ := V.P / (2 * N ^ 2 * (2 * V.P * N + 2 * V.P + 1)) with hτ
  have τ0 : 0 < τ := by positivity
  obtain ⟨way, near, mn, hn⟩ := V.ways_near τ0
  have mw : Measurable way := measurable_of_countable _
  have ip : IsProbabilityMeasure (blank π (V.nought N)) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  obtain ⟨act, wr, h⟩ := V.states_count (π := π) mw (B := thin V.exact mw) (fun w x => rfl) (fun q => V.lack_le V.mean_meas V.best_meas _) hN
  refine ⟨through mw act, wr, ?_⟩
  rw [loses_through mw]
  refine h.trans (mul_le_mul_right ?_ _)
  have a := ahead_blank (B := thin V.exact mw) (π := π) (ρ := noise V.start V.v H) (lik := fun q => ex (odds V.v V.mean H (q.1, way q.2.1, q.2.2))) (ex_meas.comp ((odds_meas V.mean_meas H).comp (by fun_prop))) (fun w x => law_density H w (way x)) N (V.nought N)
  have b := near_full (B := V.exact) (B' := thin V.exact mw) (d₁ := ENNReal.ofReal τ) (ε := ENNReal.ofReal ((2 * V.P + 1) * τ)) (M := ENNReal.ofReal (2 * V.P)) mn (fun w u => by
      refine (ENNReal.ofReal_le_ofReal ?_).trans ENNReal.ofReal_add_le
      have := (hn w u).2
      change V.best V.mean_meas w - V.value V.mean_meas (w, way (near u)) ≤ _ - V.value V.mean_meas (w, u) + _
      linarith) (fun w u => (hn w u).1) (V.lack_le V.mean_meas V.best_meas) N (d := 0) (blank π (V.nought N)) (blank π (V.nought N)) (fun F _ K _ => le_self_add)
  calc _ ≤ (full V.exact N (blank π (V.nought N)) + N * (ENNReal.ofReal (2 * V.P) * (0 + N * ENNReal.ofReal τ) + ENNReal.ofReal ((2 * V.P + 1) * τ))) + ENNReal.ofReal ((4 * H * d + 1 / 2) * V.P / N) := add_le_add (a.trans b) le_rfl
    _ = full V.exact N (blank π (V.nought N)) + ENNReal.ofReal ((4 * H * d + 1) * V.P / N) := by
        rw [zero_add, ← ENNReal.ofReal_natCast N, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by positivity), add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity)]
        congr 2
        rw [hτ]; field_simp; ring

/-- **So whoever goes by the one equation on these states is within one log of ANY agent with the whole record**, though the moves aren't known. -/
theorem moves_near [Nonempty U] [MeasurableSpace.CountablyGenerated E] {N : ℕ} (hN : 0 < N) [IsProbabilityMeasure (blank π (V.nought N))] {C : Says W (V.Few N)} (hC : Solves V.exact Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m)
    {act : ℕ → Rule (V.Few N) U} {wr : ℕ → Rule (V.Few N × Path E d H) (V.Few N)} (h : Goes V.exact Set.univ C z (blank π (V.nought N)) act wr) :
    loses V.exact (blank π (V.nought N)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 1) * (full V.exact N (blank π (V.nought N)) + ENNReal.ofReal ((4 * H * d + 1) * V.P / N))) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨act', wr', h'⟩ := V.moves_enough (π := π) hN
  exact by_one hC hz h h'

/-! ### Moves that are only nearly so -/

variable {off : ∀ h, W × U × Path E d h → Fin d → ℝ} (mo : ∀ h, Measurable (off h))

/-- Where an act leads, if what is known is only nearly so. -/
def bent (off : ∀ h, W × U × Path E d h → Fin d → ℝ) (h : ℕ) (q : W × U × Path E d h) : Fin d → ℝ := V.mean h q + off h q

include mo in
lemma bent_meas (h : ℕ) : Measurable (V.bent off h) := (V.mean_meas h).add (mo h)

/-- The body in which the acts lead to `A w · key + off`, countably many ways. -/
noncomputable abbrev rough [Countable U] : Body W U (Path E d H) := V.body (V.bent_meas mo) (V.best_meas_count _)

/-- **Moves that are only nearly linear in the features.** `off` is anything: it may hang on the world, the way, and the whole course, and isn't known. If it is at most `ζ` in each direction and `N H d ζ² (1 + 4 log N) ≤ v`, the same numbers are enough, for a factor `e³`. So `ζ` may be of the order of `1 / √N`, but for a root of the log, and needn't be of the order of `1 / N`. -/
theorem rough_enough [Countable U] [Nonempty U] [MeasurableSingletonClass U] {ζ : ℝ} (hζ : ∀ h q i, |off h q i| ≤ ζ) {N : ℕ} (hN : 0 < N) (small : N * (H * d * ζ ^ 2) * (1 + 4 * Real.log N) ≤ V.v) :
    ∃ act wr, loses (V.rough mo) (blank π (V.nought N)) act wr N ≤ ENNReal.ofReal (Real.exp 3) * (full (V.rough mo) N (blank π (V.nought N)) + ENNReal.ofReal ((4 * H * d + 5) * V.P / N)) := by
  have P0 := V.P0
  have v0 : (0 : ℝ) < V.v := by exact_mod_cast pos_iff_ne_zero.2 V.hv
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set l := 4 * Real.log N with hl
  have l0 : 0 ≤ l := mul_nonneg (by norm_num) (Real.log_nonneg (by exact_mod_cast hN))
  -- the same losses, the answers as if nothing were off
  let B : Body W U (Path E d H) := V.rough mo
  let B' : Body W U (Path E d H) := { lack := B.lack, meas := B.meas, see := law V.start V.hv V.mean_meas H, one := inferInstance }
  let e : W × U × Path E d H → ℝ := odds V.v (V.bent off) H
  let e' : W × U × Path E d H → ℝ := odds V.v V.mean H
  have me : Measurable e := odds_meas (V.bent_meas mo) H
  have me' : Measurable e' := odds_meas V.mean_meas H
  have hs : ∀ w u, B.see (w, u) = (noise V.start V.v H).withDensity fun o => ex (e (w, u, o)) := fun w u => law_density H w u
  have hs' : ∀ w u, B'.see (w, u) = (noise V.start V.v H).withDensity fun o => ex (e' (w, u, o)) := fun w u => law_density H w u
  have hM : ∀ q, B.lack q ≤ ENNReal.ofReal (2 * V.P) := V.lack_le (V.bent_meas mo) (V.best_meas_count _)
  set g := ex (H * ((l ^ 2 + l) * (d * ζ ^ 2 / (2 * V.v)))) with hg
  have g1 : 1 ≤ g := ex_one (by positivity)
  have dist : ∀ w u h x, ∑ i, (V.bent off h (w, u, x) i - V.mean h (w, u, x) i) ^ 2 ≤ d * ζ ^ 2 := fun w u h x => by
    refine (sum_le_card_nsmul _ _ (ζ ^ 2) fun i _ => ?_).trans (by simp)
    have := abs_le.1 (hζ h (w, u, x) i)
    simp only [bent, Pi.add_apply, add_sub_cancel_left]
    exact sq_le_sq' this.1 this.2
  have g2 : ∀ w u, ∫⁻ o, ex (l * (e (w, u, o) - e' (w, u, o)) + e (w, u, o)) ∂noise V.start V.v H ≤ g := fun w u => odds_moment (V.bent_meas mo) V.mean_meas V.hv l0 w u (dist w u) H
  have g3 : ∀ w u, ∫⁻ o, ex (l * (e' (w, u, o) - e (w, u, o)) + e' (w, u, o)) ∂noise V.start V.v H ≤ g := fun w u => odds_moment V.mean_meas (V.bent_meas mo) V.hv l0 w u (fun h x => by
    simp only [sub_sq_comm (V.mean h (w, u, x) _)]; exact dist w u h x) H
  have rest : N * ENNReal.ofReal (2 * V.P) * (ex (-(l * 1)) * g ^ N) ≤ ENNReal.ofReal (2 * V.P / N) := by
    have h1 : -(l * 1) + N * (H * ((l ^ 2 + l) * (d * ζ ^ 2 / (2 * V.v)))) ≤ -((2 : ℕ) * Real.log N) := by
      have h2 : N * (H * ((l ^ 2 + l) * (d * ζ ^ 2 / (2 * V.v)))) = l / 2 * (N * (H * d * ζ ^ 2) * (1 + l) / V.v) := by field_simp; ring
      have h3 : N * (H * d * ζ ^ 2) * (1 + l) / V.v ≤ 1 := (div_le_one v0).2 small
      have h4 : l / 2 * (N * (H * d * ζ ^ 2) * (1 + l) / V.v) ≤ l / 2 * 1 := by gcongr
      rw [h2]; push_cast; linarith
    have h5 : ex (-((2 : ℕ) * Real.log N)) = ENNReal.ofReal ((N : ℝ) ^ 2)⁻¹ := by rw [ex, Real.exp_neg, Real.exp_natCast_mul, Real.exp_log N0]
    rw [hg, ex_pow, ← ex_add]
    refine (mul_le_mul_right ((ex_le h1).trans h5.le) _).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_natCast N, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    congr 1; field_simp
  obtain ⟨act, wr, h⟩ := V.states_count (π := π) (way := id) measurable_id (B := B') (fun w x => rfl) hM hN
  refine ⟨act, wr, ?_⟩
  have ip : IsProbabilityMeasure (blank π (V.nought N)) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have a1 : loses B (blank π (V.nought N)) act wr N ≤ ex 1 * loses B' (blank π (V.nought N)) act wr N + ENNReal.ofReal (2 * V.P / N) := by
    have m1 : Measurable fun w => toGo B' act wr N 0 (w, V.nought N) := (toGo_meas N 0).comp (by fun_prop)
    rw [loses_toGo, loses_toGo, ← lintegral_const_mul _ m1]
    calc _ ≤ ∫⁻ w, (ex 1 * toGo B' act wr N 0 (w, V.nought N) + ENNReal.ofReal (2 * V.P / N)) ∂π := lintegral_mono fun w => (toGo_off (B' := B') me me' hs hs' hM l0 g1 (fun _ => rfl) g2 act wr N 0 _ 1).trans (add_le_add le_rfl rest)
      _ = _ := by rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
  have a2 : ahead B' π (noise V.start V.v H) (fun q => ex (e' q)) N (fun _ => 1) ≤ ex 1 * full B N (blank π (V.nought N)) + ENNReal.ofReal (2 * V.P / N) := by
    have h1 := ahead_off (B := B) (B' := B') (π := π) (ρ := noise V.start V.v H) me me' hM l0 g1 (fun _ => rfl) g3 1 N (f := fun _ => 0) (f' := fun _ => 0) measurable_const measurable_const
    simp only [ex_zero, sub_zero, mul_zero, add_zero, lintegral_const, measure_univ, mul_one] at h1
    refine h1.trans (add_le_add (mul_le_mul_right (ahead_blank (ex_meas.comp me) hs N _) _) ?_)
    simpa only [mul_one] using rest
  set F := full B N (blank π (V.nought N))
  have x1 : (1 : ℝ≥0∞) ≤ ex 1 := ex_one zero_le_one
  have x3 : ENNReal.ofReal (Real.exp 3) = ex 1 * (ex 1 * ex 1) := by rw [← ex_add, ← ex_add]; rw [ex]; norm_num
  have h' : loses B' (blank π (V.nought N)) act wr N ≤ ex 1 * (ahead B' π (noise V.start V.v H) (fun q => ex (e' q)) N (fun _ => 1) + ENNReal.ofReal ((4 * H * d + 1 / 2) * V.P / N)) := h
  calc _ ≤ ex 1 * (ex 1 * (ex 1 * F + ENNReal.ofReal (2 * V.P / N) + ENNReal.ofReal ((4 * H * d + 1 / 2) * V.P / N))) + ENNReal.ofReal (2 * V.P / N) := a1.trans (add_le_add (mul_le_mul_right (h'.trans (mul_le_mul_right (add_le_add a2 le_rfl) _)) _) le_rfl)
    _ ≤ ex 1 * (ex 1 * (ex 1 * F + ex 1 * ENNReal.ofReal (2 * V.P / N) + ex 1 * ENNReal.ofReal ((4 * H * d + 1 / 2) * V.P / N))) + ex 1 * (ex 1 * (ex 1 * ENNReal.ofReal (2 * V.P / N))) := by
        have y : ∀ x : ℝ≥0∞, x ≤ ex 1 * x := fun x => le_mul_of_one_le_left' x1
        gcongr
        · exact y _
        · exact y _
        · exact (y _).trans (mul_le_mul_right ((y _).trans (mul_le_mul_right (y _) _)) _)
    _ = ex 1 * (ex 1 * ex 1) * (F + (ENNReal.ofReal (2 * V.P / N) + ENNReal.ofReal ((4 * H * d + 1 / 2) * V.P / N) + ENNReal.ofReal (2 * V.P / N))) := by ring
    _ ≤ _ := by
        rw [x3, ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
        refine mul_le_mul_right (add_le_add le_rfl (ENNReal.ofReal_le_ofReal ?_)) _
        rw [← add_div, ← add_div]
        gcongr; linarith

/-- And so for whoever goes by the one equation on them. -/
theorem rough_near [Countable U] [Nonempty U] [MeasurableSingletonClass U] {ζ : ℝ} (hζ : ∀ h q i, |off h q i| ≤ ζ) {N : ℕ} (hN : 0 < N) (small : N * (H * d * ζ ^ 2) * (1 + 4 * Real.log N) ≤ V.v)
    [IsProbabilityMeasure (blank π (V.nought N))] {C : Says W (V.Few N)} (hC : Solves (V.rough mo) Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m)
    {act : ℕ → Rule (V.Few N) U} {wr : ℕ → Rule (V.Few N × Path E d H) (V.Few N)} (h : Goes (V.rough mo) Set.univ C z (blank π (V.nought N)) act wr) :
    loses (V.rough mo) (blank π (V.nought N)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 3) * (full (V.rough mo) N (blank π (V.nought N)) + ENNReal.ofReal ((4 * H * d + 5) * V.P / N))) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨act', wr', h'⟩ := V.rough_enough (π := π) mo hζ hN small
  exact by_one hC hz h h'
end Enough

end Moves
end MovesBelief
end Bamdp

#print axioms Bamdp.MovesBelief.claims_any
#print axioms Bamdp.MovesBelief.numbers_any
#print axioms Bamdp.MovesBelief.near_full
#print axioms Bamdp.MovesBelief.loses_through
#print axioms Bamdp.MovesBelief.toGo_off
#print axioms Bamdp.MovesBelief.ahead_off
#print axioms Bamdp.MovesBelief.law_density
#print axioms Bamdp.MovesBelief.odds_moment
#print axioms Bamdp.MovesBelief.law_near
#print axioms Bamdp.MovesBelief.wild_rare
#print axioms Bamdp.MovesBelief.l1_sep
#print axioms Bamdp.MovesBelief.net
#print axioms Bamdp.MovesBelief.plain
#print axioms Bamdp.MovesBelief.Moves.ways_near
#print axioms Bamdp.MovesBelief.Moves.best_meas
#print axioms Bamdp.MovesBelief.Moves.odds_sums
#print axioms Bamdp.MovesBelief.Moves.few_count
#print axioms Bamdp.MovesBelief.Moves.size_le
#print axioms Bamdp.MovesBelief.Moves.moves_enough
#print axioms Bamdp.MovesBelief.Moves.moves_near
#print axioms Bamdp.MovesBelief.Moves.rough_enough
#print axioms Bamdp.MovesBelief.Moves.rough_near
