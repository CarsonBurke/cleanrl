import BamdpOneEquation

/-!
# How many bits a state needs

In short. `BamdpOneEquation` says when a memory is large enough. Here are natural bodies where a small one is.

1. **It is enough that ONE agent on the states does well** (`by_one`). It may know the horizon, keep phases, do anything. Whoever goes by the equation for states is then within `3 (1 + 2 (1 + log N))` of it. So `Enough`, a condition at every law of world and state, isn't needed, and isn't shown here.
2. **Finitely many ways, keys in any directions, any prior, normal noise** (`normal_bits`, `normal_near`). `k` hidden numbers, each at most 1. The state is `p = k + |ways|` numbers on a grid: `k` sums of the answers, and how often each way was lived. About `p (2 log₂ N + log₂ (2 p far))` bits, `far = 1 + √(6 log N)`, are enough for a factor `e²` of the best agent with the whole record over `N` episodes, and so for one log.
3. **From both sides, in one body** (`both_sides`): `d` hidden bits, noisy asks, and `2 ^ d` ways to live. **`d + log₂ (2 upTo + 1)` bits are enough**, `upTo` of the order of `log (N / d)`: one bit for each hidden bit, and a count of about `log log N` bits. With no more than `d / 8` nats, `0.18 d` bits, **every** agent loses a quarter of all episodes (`few_fail`), where the best loses of the order of `d log N` (`ask_loses`, `best_least`).

## Roundings

* **They do add up, and that is paid once in the grid** (`claims`). Each state claims certain odds of the worlds. If from episode to episode the claim is off by a factor `c` at most, over all worlds, the loss is off by `c ^ N` at most. So steps of `1 / (p N)` cost a factor `e` in all, and a number up to `N far` on such a grid takes twice `log₂ N` bits, not once. That new answers wash old roundings out isn't used and isn't shown.
* **The belief needn't be normal.** The true record stands in the proof beside the state (`claims` compares odds, whatever the prior is). The agent that goes by the equation judges its states by their law, and isn't told that a rounding stands behind them.
* **Nothing about the least loss was needed** for 2: beliefs whose odds differ by a factor differ by no more than that in all that is to come (`ahead_le`), in any body with finitely many ways. So far from the corner nothing special had to be said, and what a way loses may be anything bounded.

## The doubt

* One hidden number, stay or go: a sum and two counts by the theorem. The count of stays may go, as a stay says nothing (by hand): two numbers, about `4 log₂ N` bits and a little.
* In 2 the `k²` numbers of the doubt aren't held. The counts give them: `|ways|` whole numbers. With more ways than about `k² / 2` one may hold the sums of the products of the keys in place of the counts, as `numbers` is for whatever numbers the answers' odds are made of; by hand, not written out.
* **Where every answer tells the same whatever the world, no count is needed**: so in 3.
* **A store of `k` keys** is in 2: the ways' keys may be off their `k` directions, if that changes no answer's mean by more than `1 / (2 N far)`, in any world. That is the worst case, all errors to one side. Whether an error like `1 / √N` would do isn't shown.

## The body of 3

An ask loses one and shows one of the bits, right with the chance `β`. A guess loses the share of it that is wrong. `r = β / (1 - β)`.
* The best agent with the whole record loses at least `d / (2 log r) · log (1 + N log r / d)` (`best_least`): one answer moves the odds of its bit by a factor `r` at most.
* One agent asks for each bit `upTo` times and holds the lead; then it lives by what came out. It loses no more than `slack β` times the best, a number of `β` alone (`tally_enough`), as soon as `log (1 + N log r / d) ≥ 1`. It is there for the proof only.
* The lower side holds for whatever law the state has with the world (`few_cert`), so for any writes, asks and answers. It needs that many ways may be the best: the state must be able to say which.

## Limits

* The states are made for a horizon `N`: the grid, and the count, grow with it. The agent isn't told `N`. That one finite set of states does for all `N` isn't claimed.
* In 2 the hidden numbers are bounded, and so are the means of the answers. A normal prior must be cut off, which isn't done here. There remains `2 M / N` beside the best loss, `M` the most an episode can lose.
* **Whether 2 can be had with fewer bits isn't known here**: `log log N` a number, as in 3, where each hidden number takes only two values known beforehand. No lower side is shown for 2, nor for the count in 3. From memory, not looked up: with the clock free, tests with a fixed small number of states are known (Cover), but slower.
* In 3 there is a gap between `0.18 d` and `d + log log N`.
* The factor `1 + 2 (1 + log N)` comes from `near_states` and stands beside all upper sides. What it costs to find the rules by which the equation is met isn't treated: they hang on the law of world and state.
* The state is all the agent has, but the clock is free, and its rules are.
* Moves are known.

**Not new in kind**, from memory and not looked up: sufficient statistics of exponential families on a grid; asking first and then living by it; the bound on the largest of a few sums, by exponential moments, for the lower side; learning with bounded memory.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace EnoughBits
open OneLineMemory OneEquation

/-! ## One agent on the states is enough -/

section Any
universe v
variable {W U : Type*} {O S H : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace H]
variable {B : Body W U O}

/-- **All that is asked of the states is that ONE agent on them does well**, up to the episode `N`; it may know `N`, and go by anything. Then whoever goes by the equation for states does so within `3 (1 + 2 (1 + log N))`. -/
theorem by_one {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] {C : Says W S} (hC : Solves B Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m)
    {act act' : ℕ → Rule S U} {wr wr' : ℕ → Rule (S × O) S} (h : Goes B Set.univ C z (blank π s₀) act wr) {N : ℕ} {X : ℝ≥0∞} (hX : loses B (blank π s₀) act' wr' N ≤ X) :
    loses B (blank π s₀) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * X + ∑ m ∈ range N, 2 * z m := by
  refine (near_states (act' := act') (wr' := wr') trivial (fun _ _ => trivial) hC hz h (fun _ => trivial) N).trans (add_le_add ?_ (sum_le_sum fun m _ => (two_mul _).ge))
  calc _ ≤ (1 + (2 : ℝ≥0) * logs N) * (3 * X) := by gcongr
    _ = _ := by ring

/-- What is still to be lost in the mean in the world `w` from the state `s`, in the `n` episodes after `m`. -/
noncomputable def toGo (B : Body W U O) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) : ℕ → ℕ → W × S → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, m, x => B.lack (x.1, (act m).1 x.2) + ∫⁻ o, toGo B act wr n (m + 1) (x.1, (wr m).1 (x.2, o)) ∂B.see (x.1, (act m).1 x.2)

variable {act : ℕ → Rule S U} {wr : ℕ → Rule (S × O) S}

lemma toGo_meas (n : ℕ) : ∀ m, Measurable (toGo B act wr n m) := by
  induction n with
  | zero => exact fun m => measurable_const
  | succ n ih =>
    intro m
    have h1 : Measurable fun x : W × S => B.lack (x.1, (act m).1 x.2) := B.meas.comp (way_meas _)
    have h2 : Measurable fun q : (W × S) × O => toGo B act wr n (m + 1) (q.1.1, (wr m).1 (q.1.2, q.2)) := (ih (m + 1)).comp (by have := (wr m).2; fun_prop)
    exact h1.add (Measurable.lintegral_kernel_prod_right' (κ := B.see.comap _ (way_meas (act m))) h2)

lemma toGo_is (μ : Measure (W × S)) [IsProbabilityMeasure μ] (n : ℕ) : ∀ m, ∑ j ∈ range n, lacks B (lived B μ act wr (m + j)) (act (m + j)) = ∫⁻ x, toGo B act wr n m x ∂lived B μ act wr m := by
  induction n with
  | zero => intro m; simp [toGo]
  | succ n ih =>
    intro m
    have h1 : Measurable fun x : W × S => B.lack (x.1, (act m).1 x.2) := B.meas.comp (way_meas _)
    have e : ∑ j ∈ range n, lacks B (lived B μ act wr (m + (j + 1))) (act (m + (j + 1))) = ∑ j ∈ range n, lacks B (lived B μ act wr (m + 1 + j)) (act (m + 1 + j)) := sum_congr rfl fun j _ => by rw [show m + (j + 1) = m + 1 + j by ring]
    rw [sum_range_succ', add_zero, e, ih (m + 1), add_comm]
    simp only [toGo]
    rw [lintegral_add_left h1, lived, lint_left _ _ (toGo_meas n _), lint_told _ _ (F := fun x => toGo B act wr n (m + 1) (x.1, (wr m).1 x.2)) ((toGo_meas n _).comp (left_meas _))]
    rfl

lemma loses_toGo {π : Measure W} [IsProbabilityMeasure π] (s₀ : S) (N : ℕ) : loses B (blank π s₀) act wr N = ∫⁻ w, toGo B act wr N 0 (w, s₀) ∂π := by
  have : IsProbabilityMeasure (blank π s₀) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have h := toGo_is (B := B) (act := act) (wr := wr) (blank π s₀) N 0
  simp only [zero_add] at h
  rw [loses, h, lived, blank, lintegral_map (toGo_meas _ _) (by fun_prop)]

lemma toGo_le {M : ℝ≥0∞} (hM : ∀ x, B.lack x ≤ M) (n : ℕ) : ∀ m x, toGo B act wr n m x ≤ n * M := by
  induction n with
  | zero => intro m x; simp [toGo]
  | succ n ih =>
    intro m x
    calc _ ≤ M + ∫⁻ _, n * M ∂B.see (x.1, (act m).1 x.2) := add_le_add (hM _) (lintegral_mono fun o => ih _ _)
      _ = _ := by rw [lintegral_const, measure_univ]; push_cast; ring

/-! ## The best agent, by what the record says of the worlds -/

/-- What `n` episodes lose at best, if the record has made the world `w` as likely as `l w` times what it was. `ρ`: the measure the chances are given by, `lik (w, u, o)`: how likely `o` is. -/
noncomputable def ahead (B : Body W U O) (π : Measure W) (ρ : Measure O) (lik : W × U × O → ℝ≥0∞) : ℕ → (W → ℝ≥0∞) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, l => ⨅ u, ∫⁻ w, B.lack (w, u) * l w ∂π + ∫⁻ o, ahead B π ρ lik n (fun w => l w * lik (w, u, o)) ∂ρ

variable {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}

/-- **Beliefs that differ by a factor differ by it in all that is to come.** -/
lemma ahead_le [Finite U] [Nonempty U] {a c : ℝ≥0∞} (ha : a ≠ ⊤) (hc : c ≠ ⊤) (n : ℕ) : ∀ {l l' : W → ℝ≥0∞}, (∀ w, a * l' w ≤ c * l w) → a * ahead B π ρ lik n l' ≤ c * ahead B π ρ lik n l := by
  induction n with
  | zero => intro l l' _; simp [ahead]
  | succ n ih =>
    intro l l' h
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => ∫⁻ w, B.lack (w, u) * l w ∂π + ∫⁻ o, ahead B π ρ lik n (fun w => l w * lik (w, u, o)) ∂ρ)
    rw [ahead, ahead, ← hu]
    refine (mul_le_mul_right (iInf_le _ u) a).trans ?_
    rw [mul_add, mul_add, ← lintegral_const_mul' _ _ ha, ← lintegral_const_mul' _ _ ha, ← lintegral_const_mul' _ _ hc, ← lintegral_const_mul' _ _ hc]
    refine add_le_add (lintegral_mono fun w => ?_) (lintegral_mono fun o => ih fun w => ?_)
    · calc _ = B.lack (w, u) * (a * l' w) := by ring
        _ ≤ B.lack (w, u) * (c * l w) := mul_le_mul_right (h w) _
        _ = _ := by ring
    · calc _ = a * l' w * lik (w, u, o) := by ring
        _ ≤ c * l w * lik (w, u, o) := mul_le_mul_left (h w) _
        _ = _ := by ring

variable [Countable U] [MeasurableSingletonClass U] [SFinite π] [SFinite ρ]

lemma ahead_meas (hl : Measurable lik) (n : ℕ) : ∀ {X : Type v} [MeasurableSpace X] {L : W × X → ℝ≥0∞}, Measurable L → Measurable fun x => ahead B π ρ lik n fun w => L (w, x) := by
  induction n with
  | zero => intro X _ L _; exact measurable_const
  | succ n ih =>
    intro X _ L hL
    refine Measurable.iInf fun u => Measurable.add ?_ ?_
    · have : Measurable fun q : W × X => B.lack (q.1, u) * L q := (B.meas.comp (by fun_prop)).mul hL
      exact this.lintegral_prod_left'
    · have h1 : Measurable fun q : W × (X × O) => L (q.1, q.2.1) * lik (q.1, u, q.2.2) := (hL.comp (by fun_prop)).mul (hl.comp (by fun_prop))
      exact (ih h1).lintegral_prod_right'

/-- **No agent with the whole record does better.** -/
lemma ahead_full (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (n : ℕ) : ∀ {H : Type v} [MeasurableSpace H] (R : Measure H) [SFinite R] {L : W × H → ℝ≥0∞}, Measurable L →
    ∀ (ν : Measure (W × H)) [IsProbabilityMeasure ν], ν = (π.prod R).withDensity L → ∫⁻ h, ahead B π ρ lik n (fun w => L (w, h)) ∂R ≤ full B n ν := by
  induction n with
  | zero => intro H _ R _ L _ ν _ _; simp [ahead]
  | succ n ih =>
    intro H _ R _ L hL ν _ hν
    refine le_iInf fun u => ?_
    have mu := u.2
    have h1 : Measurable fun q : W × (H × O) => L (q.1, q.2.1) * lik (q.1, u.1 q.2.1, q.2.2) := (hL.comp (by fun_prop)).mul (hl.comp (by fun_prop))
    have m1 : Measurable fun x : W × H => B.lack (x.1, u.1 x.2) := B.meas.comp (way_meas u)
    have e1 : told B ν u = (π.prod (R.prod ρ)).withDensity fun q => L (q.1, q.2.1) * lik (q.1, u.1 q.2.1, q.2.2) := by
      refine Measure.ext_of_lintegral _ fun F hF => ?_
      have m2 : Measurable fun q : (W × H) × O => lik (q.1.1, u.1 q.1.2, q.2) * F (q.1.1, (q.1.2, q.2)) := (hl.comp (by fun_prop)).mul (hF.comp (by fun_prop))
      have m6 : Measurable fun z : (W × H) × O => ((fun q : W × (H × O) => L (q.1, q.2.1) * lik (q.1, u.1 q.2.1, q.2.2)) * F) (MeasurableEquiv.prodAssoc z) := (h1.mul hF).comp MeasurableEquiv.prodAssoc.measurable
      have e5 := lintegral_prod (μ := π.prod R) (ν := ρ) _ m6.aemeasurable
      rw [lint_told ν u hF, lintegral_withDensity_eq_lintegral_mul _ h1 hF, ← (measurePreserving_prodAssoc π R ρ).lintegral_comp (h1.mul hF), e5, hν]
      have e2 : ∀ x : W × H, ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) = ∫⁻ o, lik (x.1, u.1 x.2, o) * F (x.1, (x.2, o)) ∂ρ := fun x => by
        have m7 : Measurable fun o => lik (x.1, u.1 x.2, o) := hl.comp (by fun_prop)
        have m8 : Measurable fun o => F (x.1, (x.2, o)) := hF.comp (by fun_prop)
        rw [hs, lintegral_withDensity_eq_lintegral_mul _ m7 m8]; rfl
      simp only [e2]
      rw [lintegral_withDensity_eq_lintegral_mul _ hL m2.lintegral_prod_right']
      refine lintegral_congr fun x => ?_
      simp only [Pi.mul_apply]
      have m9 : Measurable fun o => lik (x.1, u.1 x.2, o) * F (x.1, (x.2, o)) := m2.comp (measurable_const.prodMk measurable_id)
      rw [← lintegral_const_mul _ m9]
      refine lintegral_congr fun o => ?_
      simp [MeasurableEquiv.prodAssoc, mul_assoc]
    have e3 : lacks B ν u = ∫⁻ h, ∫⁻ w, B.lack (w, u.1 h) * L (w, h) ∂π ∂R := by
      rw [lacks, hν, lintegral_withDensity_eq_lintegral_mul _ hL m1, lintegral_prod_symm _ (hL.mul m1).aemeasurable]
      exact lintegral_congr fun h => lintegral_congr fun w => by simp [mul_comm]
    have m3 : Measurable fun q : W × H => B.lack (q.1, u.1 q.2) * L q := m1.mul hL
    refine le_trans ?_ (add_le_add e3.ge (ih (R.prod ρ) h1 (told B ν u) e1))
    rw [lintegral_prod _ (ahead_meas hl n h1).aemeasurable, ← lintegral_add_left m3.lintegral_prod_left']
    exact lintegral_mono fun h => iInf_le _ (u.1 h)

lemma ahead_blank [IsProbabilityMeasure π] (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (n : ℕ) (s₀ : S) : ahead B π ρ lik n (fun _ => 1) ≤ full B n (blank π s₀) := by
  have : IsProbabilityMeasure (blank π s₀) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have h := ahead_full (B := B) (π := π) hl hs n (Measure.dirac s₀) (L := fun _ => 1) measurable_const (blank π s₀) (by
    rw [withDensity_const, one_smul, Measure.prod_dirac]; rfl)
  rwa [lintegral_const, measure_univ, mul_one] at h
end Any

/-! ## States that claim what the record says, up to a factor -/

section Claims
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}
variable [Finite U] [Nonempty U] [MeasurableSingletonClass U] [Countable S] [MeasurableSingletonClass S] [IsProbabilityMeasure π] [SFinite ρ]

/-- **States that hold the record's odds up to a factor are as good as the record, up to a factor.** Each state `s` claims, after `m` episodes, odds `l m s`. If a claim, brought on by what was shown, and the next claim differ by a factor `c` at most, over all worlds, then some agent on the states loses no more than `c ^ N` times the best with the whole record. The roundings do add up; `c ^ N` is all of it. `bad`: what is shown only with a chance of `β` at most, where nothing is asked. -/
theorem claims (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ) {s₀ : S}
    (l : ℕ → S → W → ℝ≥0∞) (ml : ∀ m s, Measurable (l m s)) (l0 : l 0 s₀ = fun _ => 1) (up : ℕ → S → U → O → S) (mup : ∀ m s u, Measurable (up m s u))
    (I : ℕ → S → Prop) (I0 : I 0 s₀) (bad : U → Set O) (mbad : ∀ u, MeasurableSet (bad u)) {β M c : ℝ≥0∞} (hβ : ∀ w u, B.see (w, u) (bad u) ≤ β) (hM : ∀ x, B.lack x ≤ M) (c1 : 1 ≤ c) (ct : c ≠ ⊤)
    (step : ∀ m < N, ∀ s u o, I m s → o ∉ bad u → I (m + 1) (up m s u o) ∧ ∃ a, a ≠ ⊤ ∧ (∀ w, l m s w * lik (w, u, o) ≤ a * l (m + 1) (up m s u o) w) ∧ ∀ w, a * l (m + 1) (up m s u o) w ≤ c * (l m s w * lik (w, u, o))) :
    ∃ act wr, loses B (blank π s₀) act wr N ≤ c ^ N * full B N (blank π s₀) + c ^ N * (N * N * (β * M)) := by
  have pick : ∀ m s, ∃ u, ∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ahead B π ρ lik (N - m - 1) (fun w => l m s w * lik (w, u, o)) ∂ρ ≤ ahead B π ρ lik (N - m - 1 + 1) (l m s) := fun m s => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => ∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ahead B π ρ lik (N - m - 1) (fun w => l m s w * lik (w, u, o)) ∂ρ)
    exact ⟨u, hu.le⟩
  choose f hf using pick
  let act : ℕ → Rule S U := fun m => ⟨f m, measurable_of_countable _⟩
  let wr : ℕ → Rule (S × O) S := fun m => ⟨fun x => up m x.1 (f m x.1) x.2, measurable_from_prod_countable_right fun s => mup m s (f m s)⟩
  refine ⟨act, wr, ?_⟩
  have key : ∀ n m s, m + n = N → I m s → ∫⁻ w, toGo B act wr n m (w, s) * l m s w ∂π ≤ c ^ n * ahead B π ρ lik n (l m s) + c ^ n * (n * N * (β * M)) * ∫⁻ w, l m s w ∂π := fun n => by
    induction n with
    | zero => intro m s _ _; simp [toGo]
    | succ n ih =>
      intro m s hm hI
      obtain ⟨u, hu⟩ : ∃ u, u = f m s := ⟨_, rfl⟩
      have hf' := hf m s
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
          c ^ (n + 1) * ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) + c ^ (n + 1) * (n * N * (β * M)) * ∫⁻ w, l m s w * lik (w, u, o) ∂π + n * M * (bad u).indicator (fun o => ∫⁻ w, l m s w * lik (w, u, o) ∂π) o := fun o => by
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
            _ ≤ a * (c ^ n * ahead B π ρ lik n (l (m + 1) (up m s u o)) + c ^ n * (n * N * (β * M)) * ∫⁻ w, l (m + 1) (up m s u o) w ∂π) := mul_le_mul_right (ih (m + 1) _ (by omega) hI') _
            _ = c ^ n * (a * ahead B π ρ lik n (l (m + 1) (up m s u o))) + c ^ n * (n * N * (β * M)) * (a * ∫⁻ w, l (m + 1) (up m s u o) w ∂π) := by ring
            _ ≤ c ^ n * (c * ahead B π ρ lik n (fun w => l m s w * lik (w, u, o))) + c ^ n * (n * N * (β * M)) * (c * ∫⁻ w, l m s w * lik (w, u, o) ∂π) := by
                refine add_le_add (mul_le_mul_right (ahead_le ha ct n h2) _) (mul_le_mul_right ?_ _)
                rw [← lintegral_const_mul' _ _ ha, ← lintegral_const_mul' _ _ ct]; exact lintegral_mono h2
            _ = _ := by ring
      have mA : Measurable fun o => ahead B π ρ lik n fun w => l m s w * lik (w, u, o) := ahead_meas hl n mL
      have mm : Measurable fun o => ∫⁻ w, l m s w * lik (w, u, o) ∂π := mL.lintegral_prod_left'
      rw [e]
      refine (add_le_add le_rfl (lintegral_mono each)).trans ?_
      have m6 : Measurable fun o => c ^ (n + 1) * ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) + c ^ (n + 1) * (n * N * (β * M)) * ∫⁻ w, l m s w * lik (w, u, o) ∂π := (mA.const_mul _).add (mm.const_mul _)
      rw [lintegral_add_left m6, lintegral_add_left (mA.const_mul _), lintegral_const_mul _ mA, lintegral_const_mul _ mm, lintegral_const_mul _ (mm.indicator (mbad u)), mass]
      calc _ ≤ c ^ (n + 1) * ∫⁻ w, B.lack (w, u) * l m s w ∂π + (c ^ (n + 1) * ∫⁻ o, ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) ∂ρ + c ^ (n + 1) * (n * N * (β * M)) * ∫⁻ w, l m s w ∂π + c ^ (n + 1) * (N * M * (β * ∫⁻ w, l m s w ∂π))) := by
            refine add_le_add (le_mul_of_one_le_left' c0) (add_le_add le_rfl ((mul_le_mul' (mul_le_mul_left (by exact_mod_cast (by omega : n ≤ N)) _) lost).trans (le_mul_of_one_le_left' c0)))
        _ = c ^ (n + 1) * (∫⁻ w, B.lack (w, u) * l m s w ∂π + ∫⁻ o, ahead B π ρ lik n (fun w => l m s w * lik (w, u, o)) ∂ρ) + c ^ (n + 1) * ((n + 1 : ℕ) * N * (β * M)) * ∫⁻ w, l m s w ∂π := by push_cast; ring
        _ ≤ _ := add_le_add (mul_le_mul_right hf' _) le_rfl
  have h := key N 0 s₀ (zero_add N) I0
  simp only [l0, mul_one, lintegral_const, measure_univ] at h
  rw [loses_toGo]
  exact h.trans (add_le_add (mul_le_mul_right (ahead_blank hl hs N s₀) _) le_rfl)
end Claims

/-! ## Numbers held on a grid -/

lemma floor_meas : Measurable (Int.floor : ℝ → ℤ) := measurable_to_countable fun x => by simpa only [Int.preimage_floor_singleton] using measurableSet_Ico

/-- Whole numbers from `-Z` to `Z`. -/
abbrev Grid (Z : ℕ) := Set.Icc (-(Z : ℤ)) Z

lemma grid_card (ι : Type) [Fintype ι] (Z : ℕ) : Nat.card (ι → Grid Z) = (2 * Z + 1) ^ Fintype.card ι := by
  rw [Nat.card_fun, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_ofFinset, Int.card_Icc]
  congr 1; omega

section Numbers
variable {W U : Type*} {O ι : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [Fintype ι]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}
variable [Finite U] [Nonempty U] [MeasurableSingletonClass U] [IsProbabilityMeasure π] [SFinite ρ]

def zero (Z : ℕ) : ι → Grid Z := fun _ => ⟨0, by simp, by simp⟩

/-- **As many numbers as the answers speak of, each on a grid.** The odds after an answer change by `exp (Σ φ i w · T i u o)`, but for a factor that has nothing to do with the world and an error `ε`; `φ` is at most 1. The state holds the sums of `T`, each answer rounded to a multiple of `δ`. What it costs is a factor `exp (N (p δ + 2 ε))`, `p` the count of the numbers. -/
theorem numbers (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ)
    {φ : ι → W → ℝ} (mφ : ∀ i, Measurable (φ i)) (φ1 : ∀ i w, |φ i w| ≤ 1) {T : ι → U → O → ℝ} (mT : ∀ i u, Measurable (T i u)) {e : W → U → O → ℝ} {b : U → O → ℝ}
    (hlik : ∀ w u o, lik (w, u, o) = ENNReal.ofReal (Real.exp (∑ i, φ i w * T i u o + e w u o + b u o)))
    (bad : U → Set O) (mbad : ∀ u, MeasurableSet (bad u)) {β M : ℝ≥0∞} (hβ : ∀ w u, B.see (w, u) (bad u) ≤ β) (hM : ∀ x, B.lack x ≤ M)
    {R δ ε : ℝ} (δ0 : 0 < δ) (ε0 : 0 ≤ ε) (hT : ∀ i u o, o ∉ bad u → |T i u o| ≤ R) (he : ∀ w u o, o ∉ bad u → |e w u o| ≤ ε) {q : ℕ} (hq : R / δ + 1 ≤ q) :
    ∃ act wr, loses B (blank π (zero (N * q) : ι → Grid (N * q))) act wr N ≤ ENNReal.ofReal (Real.exp (N * (Fintype.card ι * δ + 2 * ε))) * (full B N (blank π (zero (N * q) : ι → Grid (N * q))) + N * N * (β * M)) := by
  set p : ℝ := (Fintype.card ι : ℝ) with hp
  have Z0 : (-((N * q : ℕ) : ℤ)) ≤ (N * q : ℕ) := by have : (0 : ℤ) ≤ (N * q : ℕ) := Int.natCast_nonneg _
                                                     omega
  let l : ℕ → (ι → Grid (N * q)) → W → ℝ≥0∞ := fun _ s w => ENNReal.ofReal (Real.exp (∑ i, φ i w * (δ * (s i : ℤ))))
  let up : ℕ → (ι → Grid (N * q)) → U → O → (ι → Grid (N * q)) := fun _ s u o i => Set.projIcc _ _ Z0 ((s i : ℤ) + round (T i u o / δ))
  have c1 : 1 ≤ ENNReal.ofReal (Real.exp (p * δ + 2 * ε)) := by
    rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by positivity))
  obtain ⟨act, wr, h⟩ := claims (B := B) (π := π) hl hs N (s₀ := (zero (N * q) : ι → Grid (N * q))) l (fun _ s => by
      have : Measurable fun w => ∑ i, φ i w * (δ * (s i : ℤ)) := Finset.measurable_sum _ fun i _ => (mφ i).mul_const _
      exact (Real.measurable_exp.comp this).ennreal_ofReal) (by funext w; simp [l, zero]) up (fun _ s u => Measurable.of_eval fun i => by
      have h1 : Measurable fun o => round (T i u o / δ) := by
        have : (fun o => round (T i u o / δ)) = fun o => ⌊T i u o / δ + 1 / 2⌋ := by funext o; exact round_eq _
        rw [this]; exact floor_meas.comp (((mT i u).div_const δ).add_const _)
      exact (Measurable.of_discrete (f := fun k : ℤ => Set.projIcc _ _ Z0 ((s i : ℤ) + k))).comp h1)
    (fun m s => ∀ i, |(s i : ℤ)| ≤ m * q) (by simp [zero]) bad mbad hβ hM c1 ENNReal.ofReal_ne_top (by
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
      refine ⟨fun i => by rw [s2 i]; exact s1 i, ENNReal.ofReal (Real.exp (b u o + p * (δ / 2) + ε)), ENNReal.ofReal_ne_top, fun w => ?_, fun w => ?_⟩
      · rw [hlik]; simp only [l]
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).1; have h2 := (abs_le.1 (he w u o ho)).2
        linarith
      · rw [hlik]; simp only [l]
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).2; have h2 := (abs_le.1 (he w u o ho)).1
        linarith)
  refine ⟨act, wr, h.trans (le_of_eq ?_)⟩
  rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_natCast_mul]
  exact (mul_add _ _ _).symm
end Numbers

/-! ## Answers with normal noise -/

lemma normal_density (m : ℝ) : gaussianReal m 1 = (gaussianReal 0 1).withDensity fun y => ENNReal.ofReal (Real.exp (m * y - m ^ 2 / 2)) := by
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero, gaussianReal_of_var_ne_zero _ one_ne_zero, ← withDensity_mul _ (measurable_gaussianPDF _ _) (by fun_prop)]
  congr 1
  funext y
  simp only [Pi.mul_apply, gaussianPDF, gaussianPDFReal]
  rw [← ENNReal.ofReal_mul (by positivity), mul_assoc (√_)⁻¹ (Real.exp _) (Real.exp _), ← Real.exp_add]
  congr 3
  simp only [NNReal.coe_one]; ring

lemma normal_tail {m R : ℝ} (hm : |m| ≤ 1) (hR : 1 ≤ R) : gaussianReal m 1 {y | R < |y|} ≤ ENNReal.ofReal (2 * Real.exp (-(R - 1) ^ 2 / 2)) := by
  have hm' := abs_le.1 hm
  have g : ∀ t, mgf id (gaussianReal m 1) t = Real.exp (m * t + t ^ 2 / 2) := fun t => by
    rw [mgf_gaussianReal (p := gaussianReal m 1) (X := id) (μ := m) (v := 1) (by simp)]; simp
  have up : (gaussianReal m 1).real {y | R ≤ id y} ≤ Real.exp (-(R - 1) ^ 2 / 2) := by
    refine (measure_ge_le_exp_mul_mgf (X := id) R (t := R - 1) (by linarith) (integrable_exp_mul_gaussianReal _)).trans ?_
    rw [g, ← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    nlinarith
  have low : (gaussianReal m 1).real {y | id y ≤ -R} ≤ Real.exp (-(R - 1) ^ 2 / 2) := by
    refine (measure_le_le_exp_mul_mgf (X := id) (-R) (t := -(R - 1)) (by linarith) (integrable_exp_mul_gaussianReal _)).trans ?_
    rw [g, ← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    nlinarith
  have sub : {y : ℝ | R < |y|} ⊆ {y | R ≤ id y} ∪ {y | id y ≤ -R} := fun y hy => by
    rcases lt_abs.1 (show R < |y| from hy) with h | h
    · exact Or.inl h.le
    · exact Or.inr (show y ≤ -R by linarith)
  refine (measure_mono sub).trans ((measure_union_le _ _).trans ?_)
  rw [two_mul, ENNReal.ofReal_add (Real.exp_nonneg _) (Real.exp_nonneg _)]
  exact add_le_add ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (Real.exp_nonneg _)).2 up) ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (Real.exp_nonneg _)).2 low)

section Normal
variable {W U : Type} [MeasurableSpace W] [MeasurableSpace U] [Fintype U] [Nonempty U] [MeasurableSingletonClass U]
variable {B : Body W U ℝ} {π : Measure W} [IsProbabilityMeasure π]

/-- **Finitely many ways, keys in any directions, any prior.** The way `u` is answered with `μ u w` and normal noise, and `μ u` is `Σ j, x u j · θ j`, `k` hidden numbers by the way's key, but for `ε`. The state holds `k` sums and how often each way was lived, on grids. What it loses and how the ways are ranked is anything. -/
theorem normal_numbers {k : ℕ} {μ : U → W → ℝ} (mμ : ∀ u, Measurable (μ u)) (μ1 : ∀ u w, |μ u w| ≤ 1) (hB : ∀ w u, B.see (w, u) = gaussianReal (μ u w) 1)
    {θ : Fin k → W → ℝ} (mθ : ∀ j, Measurable (θ j)) (θ1 : ∀ j w, |θ j w| ≤ 1) {x : U → Fin k → ℝ} (x1 : ∀ u j, |x u j| ≤ 1) {ε : ℝ} (hx : ∀ u w, |μ u w - ∑ j, x u j * θ j w| ≤ ε)
    {M : ℝ≥0∞} (hM : ∀ x, B.lack x ≤ M) (N : ℕ) {R δ : ℝ} (hR : 1 ≤ R) (δ0 : 0 < δ) {q : ℕ} (hq : R / δ + 1 ≤ q) :
    ∃ act wr, loses B (blank π (zero (N * q) : Fin k ⊕ U → Grid (N * q))) act wr N ≤ ENNReal.ofReal (Real.exp (N * ((k + Fintype.card U : ℕ) * δ + 2 * (R * ε)))) * (full B N (blank π (zero (N * q) : Fin k ⊕ U → Grid (N * q))) + N * N * (ENNReal.ofReal (2 * Real.exp (-(R - 1) ^ 2 / 2)) * M)) := by
  classical
  have w0 : Nonempty W := by
    by_contra h
    have := not_nonempty_iff.1 h
    exact absurd (measure_univ (μ := π)) (by rw [Measure.eq_zero_of_isEmpty π]; simp)
  have ε0 : 0 ≤ ε := (abs_nonneg _).trans (hx (Classical.arbitrary U) (Classical.arbitrary W))
  let lik : W × U × ℝ → ℝ≥0∞ := fun q => ENNReal.ofReal (Real.exp (μ q.2.1 q.1 * q.2.2 - μ q.2.1 q.1 ^ 2 / 2))
  have ml : Measurable lik := by
    have h1 : Measurable fun q : U × W => μ q.1 q.2 := measurable_from_prod_countable_right mμ
    have h2 : Measurable fun q : W × U × ℝ => μ q.2.1 q.1 := h1.comp (f := fun q : W × U × ℝ => (q.2.1, q.1)) (by fun_prop)
    exact (Real.measurable_exp.comp ((h2.mul (by fun_prop)).sub ((h2.pow_const 2).div_const 2))).ennreal_ofReal
  let φ : Fin k ⊕ U → W → ℝ := Sum.elim θ fun v w => -(μ v w ^ 2 / 2)
  let T : Fin k ⊕ U → U → ℝ → ℝ := Sum.elim (fun j u y => x u j * y) fun v u _ => if u = v then 1 else 0
  obtain ⟨act, wr, h⟩ := numbers (B := B) (π := π) (ρ := gaussianReal 0 1) ml (fun w u => by rw [hB]; exact normal_density _) N (φ := φ) (T := T)
    (by rintro (j | v)
        · exact mθ j
        · exact (((mμ v).pow_const 2).div_const 2).neg)
    (by rintro (j | v) w
        · exact θ1 j w
        · have := abs_le.1 (μ1 v w)
          simp only [φ, Sum.elim_inr, abs_neg]
          rw [abs_of_nonneg (by positivity)]; nlinarith)
    (by rintro (j | v) u
        · exact measurable_id.const_mul (x u j)
        · exact measurable_const)
    (e := fun w u y => (μ u w - ∑ j, x u j * θ j w) * y) (b := fun _ _ => 0)
    (fun w u y => by
      simp only [lik, φ, T, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, mem_univ, ite_true, add_zero]
      congr 2
      have : ∑ j, θ j w * (x u j * y) = (∑ j, x u j * θ j w) * y := by rw [sum_mul]; exact sum_congr rfl fun j _ => by ring
      rw [this]; ring)
    (fun _ => {y | R < |y|}) (fun _ => measurableSet_lt measurable_const (by fun_prop)) (fun w u => by rw [hB]; exact normal_tail (μ1 u w) hR) hM (R := R) (ε := R * ε) δ0 (by positivity)
    (by rintro (j | v) u y hy
        · have hy' : |y| ≤ R := not_lt.1 hy
          simp only [T, Sum.elim_inl, abs_mul]
          calc _ ≤ 1 * |y| := by gcongr; exact x1 u j
            _ ≤ R := by rwa [one_mul]
        · simp only [T, Sum.elim_inr]; split_ifs <;> simp <;> linarith)
    (fun w u y hy => by
      have hy' : |y| ≤ R := not_lt.1 hy
      rw [abs_mul, mul_comm]
      exact mul_le_mul hy' (hx u w) (abs_nonneg _) (by linarith)) hq
  refine ⟨act, wr, ?_⟩
  simpa only [Fintype.card_sum, Fintype.card_fin] using h

/-- How far the noise is let: `1 + √(6 log N)`. -/
noncomputable def far (N : ℕ) : ℝ := 1 + √(6 * Real.log N)

/-- How fine: the multiples of `1 / (p N)` up to `far N`, for `p` numbers. -/
noncomputable def fine (p N : ℕ) : ℕ := ⌈p * N * far N⌉₊ + 1

/-- The states: `k` sums and a count for each way, each on the grid. There are `(2 N (⌈p N far⌉ + 1) + 1) ^ p` of them, `p = k + |U|` (`grid_card`): about `p (2 log₂ N + log₂ (2 p far))` bits. -/
abbrev Few (k : ℕ) (U : Type) [Fintype U] (N : ℕ) := Fin k ⊕ U → Grid (N * fine (k + Fintype.card U) N)

/-- **For `N` episodes so many bits are enough for a factor `e²`**, if the keys are off by no more than `1 / (2 N far)`. -/
theorem normal_bits {k : ℕ} {μ : U → W → ℝ} (mμ : ∀ u, Measurable (μ u)) (μ1 : ∀ u w, |μ u w| ≤ 1) (hB : ∀ w u, B.see (w, u) = gaussianReal (μ u w) 1)
    {θ : Fin k → W → ℝ} (mθ : ∀ j, Measurable (θ j)) (θ1 : ∀ j w, |θ j w| ≤ 1) {x : U → Fin k → ℝ} (x1 : ∀ u j, |x u j| ≤ 1) {ε : ℝ} (hx : ∀ u w, |μ u w - ∑ j, x u j * θ j w| ≤ ε)
    {M : ℝ≥0∞} (hM : ∀ x, B.lack x ≤ M) {N : ℕ} (hN : 0 < N) (hε : 2 * (N * (far N * ε)) ≤ 1) :
    ∃ act wr, loses B (blank π (zero _ : Few k U N)) act wr N ≤ ENNReal.ofReal (Real.exp 2) * (full B N (blank π (zero _ : Few k U N)) + 2 * M / N) := by
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have p0 : 0 < k + Fintype.card U := by have := Fintype.card_pos (α := U); omega
  have p0' : (0 : ℝ) < (k + Fintype.card U : ℕ) := by exact_mod_cast p0
  have f1 : 1 ≤ far N := by rw [far]; have := Real.sqrt_nonneg (6 * Real.log N); linarith
  obtain ⟨act, wr, h⟩ := normal_numbers (B := B) (π := π) mμ μ1 hB mθ θ1 x1 hx hM N (δ := 1 / ((k + Fintype.card U : ℕ) * N)) f1 (by positivity) (q := fine (k + Fintype.card U) N) (by
    have h1 := Nat.le_ceil (((k + Fintype.card U : ℕ) : ℝ) * N * far N)
    have h2 : far N / (1 / (((k + Fintype.card U : ℕ) : ℝ) * N)) = ((k + Fintype.card U : ℕ) : ℝ) * N * far N := by field_simp
    have h3 : ((fine (k + Fintype.card U) N : ℕ) : ℝ) = (⌈((k + Fintype.card U : ℕ) : ℝ) * N * far N⌉₊ : ℝ) + 1 := by rw [fine]; push_cast; rfl
    rw [h2, h3]; linarith)
  refine ⟨act, wr, h.trans (mul_le_mul' (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)) (add_le_add le_rfl ?_))⟩
  · have : N * ((k + Fintype.card U : ℕ) * (1 / ((k + Fintype.card U : ℕ) * N))) = (1 : ℝ) := by field_simp
    rw [mul_add, this]; linarith
  · have e1 : Real.exp (-(far N - 1) ^ 2 / 2) = ((N : ℝ) ^ 3)⁻¹ := by
      have l0 : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
      rw [far, add_sub_cancel_left, Real.sq_sqrt (by positivity), show -(6 * Real.log N) / 2 = -((3 : ℕ) * Real.log N) by push_cast; ring, Real.exp_neg, Real.exp_natCast_mul, Real.exp_log N0]
    have Nt : (N : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top N
    have Nz : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast hN.ne'
    have e2 : ENNReal.ofReal (2 * ((N : ℝ) ^ 3)⁻¹) = 2 * ((N : ℝ≥0∞)⁻¹) ^ 3 := by
      rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_pow N0.le, ENNReal.ofReal_natCast, ENNReal.inv_pow]; simp
    rw [e1, e2, div_eq_mul_inv]
    have e3 : (N : ℝ≥0∞) * (N : ℝ≥0∞)⁻¹ = 1 := ENNReal.mul_inv_cancel Nz Nt
    refine le_of_eq ?_
    calc _ = ((N : ℝ≥0∞) * (N : ℝ≥0∞)⁻¹) * ((N : ℝ≥0∞) * (N : ℝ≥0∞)⁻¹) * (2 * M * (N : ℝ≥0∞)⁻¹) := by ring
      _ = _ := by rw [e3, one_mul, one_mul]

/-- **So whoever goes by the equation for these states is within one log of ANY agent with the whole record.** It needs to know neither `N` nor that a rounding stands behind the states. -/
theorem normal_near {k : ℕ} {μ : U → W → ℝ} (mμ : ∀ u, Measurable (μ u)) (μ1 : ∀ u w, |μ u w| ≤ 1) (hB : ∀ w u, B.see (w, u) = gaussianReal (μ u w) 1)
    {θ : Fin k → W → ℝ} (mθ : ∀ j, Measurable (θ j)) (θ1 : ∀ j w, |θ j w| ≤ 1) {x : U → Fin k → ℝ} (x1 : ∀ u j, |x u j| ≤ 1) {ε : ℝ} (hx : ∀ u w, |μ u w - ∑ j, x u j * θ j w| ≤ ε)
    {M : ℝ≥0∞} (hM : ∀ x, B.lack x ≤ M) {N : ℕ} (hN : 0 < N) (hε : 2 * (N * (far N * ε)) ≤ 1)
    [IsProbabilityMeasure (blank π (zero _ : Few k U N))] {C : Says W (Few k U N)} (hC : Solves B Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m) {act : ℕ → Rule (Few k U N) U} {wr : ℕ → Rule (Few k U N × ℝ) (Few k U N)} (h : Goes B Set.univ C z (blank π (zero _ : Few k U N)) act wr) :
    loses B (blank π (zero _ : Few k U N)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 2) * (full B N (blank π (zero _ : Few k U N)) + 2 * M / N)) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨act', wr', h'⟩ := normal_bits (B := B) (π := π) mμ μ1 hB mθ θ1 x1 hx hM hN hε
  exact by_one hC hz h h'
end Normal

/-! ## A body of `d` hidden bits, from both sides -/

abbrev Bits (d : ℕ) := Fin d → Bool
/-- `(true, i, _)` asks for bit `i`, `(false, _, x)` lives by the guess `x`. -/
abbrev Ways (d : ℕ) := Bool × Fin d × Bits d

/-- The share of the bits that are wrong. -/
noncomputable def wrong {d : ℕ} (w x : Bits d) : ℝ≥0∞ := (d : ℝ≥0∞)⁻¹ * ∑ j, if x j = w j then 0 else 1

noncomputable def said {d : ℕ} (β : ℝ) (x : Bits d × Ways d) : Measure Bool :=
  if x.2.1 then ENNReal.ofReal β • Measure.dirac (x.1 x.2.2.1) + ENNReal.ofReal (1 - β) • Measure.dirac (!x.1 x.2.2.1) else Measure.dirac true

lemma one_said {d : ℕ} {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (x : Bits d × Ways d) : IsProbabilityMeasure (said β x) := by
  unfold said
  split_ifs
  · refine ⟨?_⟩
    rw [add_apply, smul_apply, smul_apply, measure_univ, measure_univ, smul_eq_mul, smul_eq_mul, mul_one, mul_one, ← ENNReal.ofReal_add h0 (by linarith)]
    simp
  · infer_instance

/-- **The body**: an ask loses one and shows one of the bits, right with the chance `β`. To live by a guess loses the share of it that is wrong, and shows nothing. -/
noncomputable def bits (d : ℕ) (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) : Body (Bits d) (Ways d) Bool where
  lack x := if x.2.1 then 1 else wrong x.1 x.2.2.2
  meas := measurable_of_countable _
  see := Kernel.ofFunOfCountable (said β)
  one := ⟨fun x => one_said h0 h1 x⟩

/-- All worlds alike. -/
noncomputable def coins (d : ℕ) : Measure (Bits d) := ((2 : ℝ≥0∞) ^ d)⁻¹ • Measure.count

lemma lint_coins {d : ℕ} (F : Bits d → ℝ≥0∞) : ∫⁻ w, F w ∂coins d = ((2 : ℝ≥0∞) ^ d)⁻¹ * ∑ w, F w := by
  rw [coins, lintegral_smul_measure, lintegral_count, tsum_fintype, smul_eq_mul]

lemma two_pow_inv (d : ℕ) : ((2 : ℝ≥0∞) ^ d)⁻¹ * 2 ^ d = 1 := ENNReal.inv_mul_cancel (by simp) (by finiteness)

instance (d : ℕ) : IsProbabilityMeasure (coins d) := ⟨by
  have := lint_coins (d := d) fun _ => 1
  rw [lintegral_one] at this
  rw [this]; simpa using two_pow_inv d⟩

/-! ### With few states every agent fails -/

/-- How far a guess agrees: right ones less wrong ones. -/
noncomputable def agree {d : ℕ} (w x : Bits d) : ℝ := ∑ j, if x j = w j then 1 else -1

lemma wrong_agree {d : ℕ} (hd : 0 < d) (w x : Bits d) : wrong w x = ENNReal.ofReal ((1 - agree w x / d) / 2) := by
  have d0 : (0 : ℝ) < d := by exact_mod_cast hd
  have e : ∑ j, (if x j = w j then (0 : ℝ≥0∞) else 1) = ENNReal.ofReal (∑ j, if x j = w j then (0 : ℝ) else 1) := by
    rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => by split_ifs <;> simp]
    exact sum_congr rfl fun j _ => by split_ifs <;> simp
  rw [wrong, e, ← ENNReal.ofReal_natCast d, ← ENNReal.ofReal_inv_of_pos d0, ← ENNReal.ofReal_mul (by positivity)]
  congr 1
  have : agree w x = d - 2 * ∑ j, if x j = w j then (0 : ℝ) else 1 := by
    have h : ∀ j, (if x j = w j then (1 : ℝ) else -1) = 1 - 2 * (if x j = w j then (0 : ℝ) else 1) := fun j => by split_ifs <;> norm_num
    rw [agree, sum_congr rfl fun j _ => h j, sum_sub_distrib, ← mul_sum]; simp
  rw [this]; field_simp; ring

lemma agree_mean {d : ℕ} (x : Bits d) : ((2 : ℝ) ^ d)⁻¹ * ∑ w, Real.exp (agree w x / 2) ≤ Real.exp (d / 8) := by
  have e : ∑ w : Bits d, Real.exp (agree w x / 2) = ∏ j : Fin d, ∑ b : Bool, Real.exp ((if x j = b then 1 else -1) / 2) := by
    rw [Finset.prod_univ_sum, Fintype.piFinset_univ]
    exact sum_congr rfl fun w _ => by rw [agree, sum_div, Real.exp_sum]
  have e2 : ∀ j, ∑ b : Bool, Real.exp ((if x j = b then (1 : ℝ) else -1) / 2) = 2 * Real.cosh (1 / 2) := fun j => by
    rw [Real.cosh_eq]; cases x j <;> simp <;> ring_nf
  rw [e, prod_congr rfl fun j _ => e2 j, prod_const, card_univ, Fintype.card_fin, mul_pow, ← mul_assoc, inv_mul_cancel₀ (by positivity), one_mul]
  calc _ ≤ Real.exp ((1 / 2) ^ 2 / 2) ^ d := pow_le_pow_left₀ (Real.cosh_pos _).le (Real.cosh_le_exp_half_sq _) d
    _ = _ := by rw [← Real.exp_natCast_mul]; congr 1; ring

section Few
variable {S : Type} [MeasurableSpace S] [Fintype S] [MeasurableSingletonClass S]
variable {d : ℕ} {β : ℝ} {h0 : 0 ≤ β} {h1 : β ≤ 1}

/-- **Whatever law the state has with the world**: with no more than `exp (d / 8)` states an episode loses a quarter at the least. -/
theorem few_cert (hd : 2 ≤ d) (hS : (Fintype.card S : ℝ) ≤ Real.exp (d / 8)) (ν : Measure (Bits d × S)) [IsProbabilityMeasure ν] (hν : ν.map Prod.fst = coins d) : ENNReal.ofReal (1 / 4) ≤ cert (bits d β h0 h1) ν := by
  refine le_iInf fun u => ?_
  have d0 : (0 : ℝ) < d := by exact_mod_cast (by omega : 0 < d)
  have d2 : (2 : ℝ) ≤ d := by exact_mod_cast hd
  have Sn : Nonempty S := by
    by_contra h
    have := not_nonempty_iff.1 h
    exact absurd (measure_univ (μ := ν)) (by rw [Measure.eq_zero_of_isEmpty ν]; simp)
  have K0 : (0 : ℝ) < Fintype.card S := by exact_mod_cast Fintype.card_pos
  set K : ℝ := (Fintype.card S : ℝ) with hK
  let t : S → Bits d → ℝ := fun s w => Real.exp (agree w (u.1 s).2.2 / 2 - d / 8) / K
  have t0 : ∀ s w, 0 ≤ t s w := fun s w => by positivity
  let G : Bits d → ℝ := fun w => ∑ s, t s w
  have G0 : ∀ w, 0 ≤ G w := fun w => sum_nonneg fun s _ => t0 s w
  have mean : ∫⁻ x, ENNReal.ofReal (G x.1 / d) ∂ν ≤ ENNReal.ofReal (1 / d) := by
    have m1 : Measurable fun w : Bits d => ENNReal.ofReal (G w / d) := measurable_of_countable _
    rw [← lintegral_map m1 measurable_fst, hν, lint_coins, ← ENNReal.ofReal_sum_of_nonneg fun w _ => div_nonneg (G0 w) d0.le]
    have e2 : ((2 : ℝ≥0∞) ^ d)⁻¹ = ENNReal.ofReal ((2 : ℝ) ^ d)⁻¹ := by
      rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_pow (by norm_num)]; simp
    rw [e2, ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [← sum_div, ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ d0.le
    simp only [G]
    rw [sum_comm, mul_sum]
    calc _ ≤ ∑ _s : S, 1 / K := sum_le_sum fun s _ => by
          have h := agree_mean (u.1 s).2.2
          simp only [t, Real.exp_sub]
          rw [← sum_div, ← sum_div, ← mul_div_assoc, ← mul_div_assoc]
          refine div_le_div_of_nonneg_right ?_ K0.le
          rw [div_le_one (Real.exp_pos _)]; exact h
      _ = 1 := by rw [sum_const, card_univ, nsmul_eq_mul, ← hK]; field_simp
  have each : ∀ x : Bits d × S, ENNReal.ofReal (1 / 4) + ENNReal.ofReal (1 / d) ≤ (bits d β h0 h1).lack (x.1, u.1 x.2) + ENNReal.ofReal (G x.1 / d) := fun x => by
    obtain ⟨w, s⟩ := x
    rw [← ENNReal.ofReal_add (by norm_num) (by positivity)]
    by_cases k : (u.1 s).1 = true
    · have : (bits d β h0 h1).lack (w, u.1 s) = ENNReal.ofReal 1 := by simp [bits, k]
      rw [this, ← ENNReal.ofReal_add zero_le_one (div_nonneg (G0 w) d0.le)]
      refine ENNReal.ofReal_le_ofReal ?_
      have h2 : 1 / (d : ℝ) ≤ 1 / 2 := one_div_le_one_div_of_le two_pos d2
      have := div_nonneg (G0 w) d0.le
      linarith
    · have : (bits d β h0 h1).lack (w, u.1 s) = ENNReal.ofReal ((1 - agree w (u.1 s).2.2 / d) / 2) := by
        rw [← wrong_agree (by omega)]; simp [bits, k]
      rw [this]
      refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
      set y := agree w (u.1 s).2.2 with hy
      have g1 : t s w ≤ G w := single_le_sum (f := fun s => t s w) (fun s _ => t0 s w) (mem_univ s)
      have g2 : 1 + (y / 2 - d / 8 - Real.log K) ≤ t s w := by
        have e : t s w = Real.exp (y / 2 - d / 8 - Real.log K) := by
          simp only [t]; rw [Real.exp_sub (y / 2 - d / 8), Real.exp_log K0]
        rw [e, add_comm]; exact Real.add_one_le_exp _
      have g3 : Real.log K ≤ d / 8 := (Real.log_le_iff_le_exp K0).2 hS
      have g4 : 1 + y / 2 - d / 4 ≤ G w := by linarith
      have g5 : (1 + y / 2 - d / 4) / d ≤ G w / d := div_le_div_of_nonneg_right g4 d0.le
      have g6 : (1 + y / 2 - d / 4) / d = 1 / d + y / d / 2 - 1 / 4 := by field_simp
      linarith
  have h := lintegral_mono each (μ := ν)
  have m2 : Measurable fun x : Bits d × S => (bits d β h0 h1).lack (x.1, u.1 x.2) := (bits d β h0 h1).meas.comp (way_meas u)
  rw [lintegral_const, measure_univ, mul_one, lintegral_add_left m2] at h
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 (h.trans (add_le_add le_rfl mean))

/-- So every agent on them loses a quarter of all episodes, however it chooses, writes and asks. -/
theorem few_fail (hd : 2 ≤ d) (hS : (Fintype.card S : ℝ) ≤ Real.exp (d / 8)) (s₀ : S) (act : ℕ → Rule S (Ways d)) (wr : ℕ → Rule (S × Bool) S) (N : ℕ) : N * ENNReal.ofReal (1 / 4) ≤ loses (bits d β h0 h1) (blank (coins d) s₀) act wr N := by
  have : IsProbabilityMeasure (blank (coins d) s₀) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  rw [loses, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
  exact sum_le_sum fun m _ => (few_cert hd hS _ (lived_world (blank_fst (coins d) s₀) m)).trans (iInf_le _ _)
end Few

/-! ### The best agent must ask -/

def flip {d : ℕ} (i : Fin d) (w : Bits d) : Bits d := Function.update w i (!w i)

lemma flip_flip {d : ℕ} (i : Fin d) (w : Bits d) : flip i (flip i w) = w := by
  funext j; by_cases h : j = i
  · subst h; simp [flip]
  · simp [flip, h]

def flips {d : ℕ} (i : Fin d) : Bits d ≃ Bits d := ⟨flip i, flip i, flip_flip i, flip_flip i⟩

noncomputable def chance {d : ℕ} (β : ℝ) (x : Bits d × Ways d × Bool) : ℝ≥0∞ :=
  if x.2.1.1 then (if x.2.2 = x.1 x.2.1.2.1 then ENNReal.ofReal β else ENNReal.ofReal (1 - β)) else if x.2.2 then 1 else 0

section Best
variable {d : ℕ} {β : ℝ} {h0 : 0 ≤ β} {h1 : β ≤ 1}

lemma see_chance (w : Bits d) (u : Ways d) : (bits d β h0 h1).see (w, u) = Measure.count.withDensity fun o => chance β (w, u, o) := by
  change said β (w, u) = _
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  rw [lintegral_withDensity_eq_lintegral_mul _ (measurable_of_countable _) hF, lintegral_count, tsum_fintype, Fintype.sum_bool]
  obtain ⟨k, i, x⟩ := u
  cases k
  · simp [said, chance]
  · cases hw : w i <;> simp [said, chance, hw, add_comm]

/-- The least that is still to be lost in `n` episodes on a bit asked for `k` times. -/
noncomputable def owed (d : ℕ) (r : ℝ) (n k : ℕ) : ℝ := (2 * Real.log r)⁻¹ * Real.log (1 + n * (Real.log r / d * (r ^ k)⁻¹))

lemma owed_pos {r : ℝ} (hr : 1 < r) (n k : ℕ) : 0 ≤ owed d r n k := by
  have l0 := Real.log_pos hr
  have : 0 < r := by linarith
  exact mul_nonneg (by positivity) (Real.log_nonneg (by have : 0 ≤ n * (Real.log r / d * (r ^ k)⁻¹) := by positivity
                                                        linarith))

lemma owed_time {r : ℝ} (hd : 0 < d) (hr : 1 < r) (n k : ℕ) : owed d r (n + 1) k ≤ owed d r n k + (d : ℝ)⁻¹ * ((r ^ k)⁻¹ / 2) := by
  have l0 := Real.log_pos hr
  have r0 : 0 < r := by linarith
  have d0 : (0 : ℝ) < d := by exact_mod_cast hd
  set y := Real.log r / d * (r ^ k)⁻¹ with hy
  have y0 : 0 < y := by positivity
  have a0 : 0 < 1 + n * y := by positivity
  have h : Real.log (1 + (n + 1 : ℕ) * y) ≤ Real.log (1 + n * y) + y := by
    have h2 : 1 + (n + 1 : ℕ) * y ≤ (1 + n * y) * Real.exp y := by
      have := Real.add_one_le_exp y
      push_cast
      nlinarith [mul_nonneg (mul_nonneg (Nat.cast_nonneg (α := ℝ) n) y0.le) y0.le]
    calc _ ≤ Real.log ((1 + n * y) * Real.exp y) := Real.log_le_log (by positivity) h2
      _ = _ := by rw [Real.log_mul a0.ne' (Real.exp_pos _).ne', Real.log_exp]
  calc _ ≤ (2 * Real.log r)⁻¹ * (Real.log (1 + n * y) + y) := mul_le_mul_of_nonneg_left h (by positivity)
    _ = _ := by rw [owed, ← hy, mul_add]; congr 1; rw [hy]; field_simp

lemma owed_ask {r : ℝ} (hr : 1 < r) (n k : ℕ) : owed d r n k ≤ owed d r n (k + 1) + 1 / 2 := by
  have l0 := Real.log_pos hr
  have r0 : 0 < r := by linarith
  set y := Real.log r / d * (r ^ (k + 1))⁻¹ with hy
  have y0 : 0 ≤ y := by positivity
  have e : Real.log r / d * (r ^ k)⁻¹ = r * y := by rw [hy, pow_succ]; field_simp
  have h : Real.log (1 + n * (r * y)) ≤ Real.log (1 + n * y) + Real.log r := by
    rw [← Real.log_mul (by positivity) r0.ne']
    exact Real.log_le_log (by positivity) (by nlinarith)
  rw [owed, owed, e, ← hy]
  calc _ ≤ (2 * Real.log r)⁻¹ * (Real.log (1 + n * y) + Real.log r) := mul_le_mul_of_nonneg_left h (by positivity)
    _ = _ := by rw [mul_add]; congr 1; field_simp

lemma wrong_least {r : ℝ} (hr : 1 < r) {l : Bits d → ℝ≥0∞} {k : Fin d → ℕ} (hl : ∀ i w, l (flip i w) ≤ ENNReal.ofReal (r ^ k i) * l w) (x : Bits d) :
    ENNReal.ofReal (∑ j, (d : ℝ)⁻¹ * ((r ^ k j)⁻¹ / 2)) * ∑ w, l w ≤ ∑ w, wrong w x * l w := by
  have r0 : 0 < r := by linarith
  have one : ∀ j, ENNReal.ofReal ((r ^ k j)⁻¹ / 2) * ∑ w, l w ≤ ∑ w, (if x j = w j then 0 else 1) * l w := fun j => by
    set A := ∑ w, (if x j = w j then (0 : ℝ≥0∞) else 1) * l w with hA
    have a1 : ∑ w, (if x j = w j then (1 : ℝ≥0∞) else 0) * l w ≤ ENNReal.ofReal (r ^ k j) * A := by
      rw [← Equiv.sum_comp (flips j), hA, mul_sum]
      refine sum_le_sum fun w _ => ?_
      have e : (flips j w) j = !w j := by simp [flips, flip]
      rw [e]
      have h2 := hl j w
      by_cases h : x j = w j
      · simp [h]
      · have : x j = !w j := by cases hx : x j <;> cases hw : w j <;> simp_all
        simp only [this, Bool.not_eq_self, ite_true, one_mul, ite_false]
        exact h2
    have a2 : ∑ w, l w = A + ∑ w, (if x j = w j then (1 : ℝ≥0∞) else 0) * l w := by
      rw [hA, ← sum_add_distrib]; exact sum_congr rfl fun w _ => by split_ifs <;> simp
    have rk : 1 ≤ r ^ k j := one_le_pow₀ hr.le
    calc _ ≤ ENNReal.ofReal ((r ^ k j)⁻¹ / 2) * (A + ENNReal.ofReal (r ^ k j) * A) := by rw [a2]; gcongr
      _ = ENNReal.ofReal ((r ^ k j)⁻¹ / 2 * (1 + r ^ k j)) * A := by
          rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_one]; ring
      _ ≤ 1 * A := by
          gcongr
          rw [ENNReal.ofReal_le_one]
          have : 0 < r ^ k j := by positivity
          rw [inv_eq_one_div, div_div, div_mul_eq_mul_div, div_le_one (by positivity)]; linarith
      _ = A := one_mul _
  have e : ENNReal.ofReal (∑ j, (d : ℝ)⁻¹ * ((r ^ k j)⁻¹ / 2)) = ∑ j, ENNReal.ofReal (d : ℝ)⁻¹ * ENNReal.ofReal ((r ^ k j)⁻¹ / 2) := by
    rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
    exact sum_congr rfl fun j _ => ENNReal.ofReal_mul (by positivity)
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp
  have d0 : (0 : ℝ) < d := by exact_mod_cast hd
  rw [e, sum_mul]
  calc _ ≤ ∑ j : Fin d, (d : ℝ≥0∞)⁻¹ * ∑ w, (if x j = w j then 0 else 1) * l w := sum_le_sum fun j _ => by
        rw [mul_assoc, ENNReal.ofReal_inv_of_pos d0, ENNReal.ofReal_natCast]; exact mul_le_mul_right (one j) _
    _ = _ := by
        rw [← mul_sum, sum_comm, mul_sum]
        refine sum_congr rfl fun w _ => ?_
        rw [wrong, ← sum_mul, mul_assoc]

lemma owed_ahead (hd : 0 < d) (hβ : 1 / 2 < β) (hβ1 : β < 1) (n : ℕ) : ∀ {l : Bits d → ℝ≥0∞} {k : Fin d → ℕ}, (∀ i w, l (flip i w) ≤ ENNReal.ofReal ((β / (1 - β)) ^ k i) * l w) →
    ENNReal.ofReal (∑ j, owed d (β / (1 - β)) n (k j)) * ∫⁻ w, l w ∂coins d ≤ ahead (bits d β h0 h1) (coins d) Measure.count (chance β) n l := by
  have b0 : 0 < 1 - β := by linarith
  have hr : 1 < β / (1 - β) := by rw [one_lt_div b0]; linarith
  set r := β / (1 - β) with hrd
  have r0 : 0 < r := by linarith
  have d0 : (0 : ℝ) < d := by exact_mod_cast hd
  induction n with
  | zero => intro l k _; simp [owed]
  | succ n ih =>
    intro l k hl
    refine le_iInf fun u => ?_
    obtain ⟨a, i, x⟩ := u
    have time : ∑ j, owed d r (n + 1) (k j) ≤ ∑ j, owed d r n (k j) + ∑ j, (d : ℝ)⁻¹ * ((r ^ k j)⁻¹ / 2) := by
      rw [← sum_add_distrib]; exact sum_le_sum fun j _ => owed_time hd hr n (k j)
    have O0 : ∀ k : Fin d → ℕ, 0 ≤ ∑ j, owed d r n (k j) := fun k => sum_nonneg fun j _ => owed_pos hr _ _
    rw [lintegral_count, tsum_fintype, Fintype.sum_bool]
    cases a
    · have e1 : (fun w => l w * chance β (w, (false, i, x), true)) = l := by funext w; simp [chance]
      rw [e1]
      calc _ ≤ ENNReal.ofReal (∑ j, (d : ℝ)⁻¹ * ((r ^ k j)⁻¹ / 2)) * ∫⁻ w, l w ∂coins d + ENNReal.ofReal (∑ j, owed d r n (k j)) * ∫⁻ w, l w ∂coins d := by
            rw [← add_mul, ← ENNReal.ofReal_add (sum_nonneg fun _ _ => by positivity) (O0 k)]
            exact mul_le_mul_left (ENNReal.ofReal_le_ofReal (time.trans (add_comm _ _).le)) _
        _ ≤ ∫⁻ w, wrong w x * l w ∂coins d + ahead (bits d β h0 h1) (coins d) Measure.count (chance β) n l := by
            refine add_le_add ?_ (ih hl)
            rw [lint_coins, lint_coins, mul_left_comm]
            exact mul_le_mul_right (wrong_least hr hl x) _
        _ ≤ _ := by
            simp only [bits, Bool.false_eq_true, ite_false]
            exact add_le_add le_rfl le_self_add
    · let k' : Fin d → ℕ := Function.update k i (k i + 1)
      have more : ∑ j, owed d r n (k j) ≤ ∑ j, owed d r n (k' j) + 1 / 2 := by
        have : ∀ j, owed d r n (k j) ≤ owed d r n (k' j) + if j = i then 1 / 2 else 0 := fun j => by
          by_cases h : j = i
          · subst h; simp only [k', Function.update_self, ite_true]; exact owed_ask hr _ _
          · simp [k', h]
        refine (sum_le_sum fun j _ => this j).trans (le_of_eq ?_)
        rw [sum_add_distrib, sum_ite_eq' univ i]; simp
      have small : ∑ j, (d : ℝ)⁻¹ * ((r ^ k j)⁻¹ / 2) ≤ 1 / 2 := by
        calc _ ≤ ∑ _j : Fin d, (d : ℝ)⁻¹ * (1 / 2) := sum_le_sum fun j _ => by
              have : (r ^ k j)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (one_le_pow₀ hr.le)
              gcongr
          _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp
      have flipped : ∀ o, ∀ i' w, l (flip i' w) * chance β (flip i' w, (true, i, x), o) ≤ ENNReal.ofReal (r ^ k' i') * (l w * chance β (w, (true, i, x), o)) := fun o i' w => by
        by_cases h : i' = i
        · subst h
          have e : (flip i' w) i' = !w i' := by simp [flip]
          have c : chance β (flip i' w, (true, i', x), o) ≤ ENNReal.ofReal r * chance β (w, (true, i', x), o) := by
            simp only [chance, e, ite_true]
            by_cases ho : o = w i'
            · have : o ≠ !w i' := by rw [ho]; simp
              rw [ite_eq_right this, ite_eq_left ho, ← ENNReal.ofReal_mul r0.le]
              refine ENNReal.ofReal_le_ofReal ?_
              nlinarith
            · have : o = !w i' := by cases hx : o <;> cases hw : w i' <;> simp_all
              rw [ite_eq_left this, ite_eq_right ho, ← ENNReal.ofReal_mul r0.le]
              refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
              rw [hrd]; field_simp
          simp only [k', Function.update_self, pow_succ]
          rw [ENNReal.ofReal_mul (by positivity)]
          calc _ ≤ (ENNReal.ofReal (r ^ k i') * l w) * (ENNReal.ofReal r * chance β (w, (true, i', x), o)) := mul_le_mul' (hl i' w) c
            _ = _ := by ring
        · have e : (flip i' w) i = w i := by simp [flip, Ne.symm h]
          have c : chance β (flip i' w, (true, i, x), o) = chance β (w, (true, i, x), o) := by simp [chance, e]
          rw [c, ← mul_assoc]
          simp only [k', Function.update_of_ne h]
          exact mul_le_mul_left (hl i' w) _
      have mass : ∫⁻ w, l w * chance β (w, (true, i, x), true) ∂coins d + ∫⁻ w, l w * chance β (w, (true, i, x), false) ∂coins d = ∫⁻ w, l w ∂coins d := by
        rw [← lintegral_add_left (measurable_of_countable _)]
        refine lintegral_congr fun w => ?_
        rw [← mul_add]
        have : chance β (w, (true, i, x), true) + chance β (w, (true, i, x), false) = 1 := by
          have e : ENNReal.ofReal β + ENNReal.ofReal (1 - β) = 1 := by rw [← ENNReal.ofReal_add h0 (by linarith)]; simp
          cases hw : w i <;> simp [chance, hw, e, add_comm (ENNReal.ofReal (1 - β))]
        rw [this, mul_one]
      calc _ ≤ ENNReal.ofReal (1 + ∑ j, owed d r n (k' j)) * ∫⁻ w, l w ∂coins d := mul_le_mul_left (ENNReal.ofReal_le_ofReal (by linarith)) _
        _ = ∫⁻ w, l w ∂coins d + (ENNReal.ofReal (∑ j, owed d r n (k' j)) * ∫⁻ w, l w * chance β (w, (true, i, x), true) ∂coins d + ENNReal.ofReal (∑ j, owed d r n (k' j)) * ∫⁻ w, l w * chance β (w, (true, i, x), false) ∂coins d) := by
            rw [ENNReal.ofReal_add zero_le_one (O0 k'), ENNReal.ofReal_one, add_mul, one_mul, ← mul_add, mass]
        _ ≤ _ := by
            refine add_le_add (le_of_eq ?_) (add_le_add (ih (flipped true)) (ih (flipped false)))
            simp [bits]

/-- **What the best agent with the whole record loses at least**: `d / (2 log r) · log (1 + N log r / d)`, `r = β / (1 - β)`. -/
theorem best_least {S : Type} [MeasurableSpace S] (s₀ : S) (hd : 0 < d) (hβ : 1 / 2 < β) (hβ1 : β < 1) (N : ℕ) :
    ENNReal.ofReal (d * ((2 * Real.log (β / (1 - β)))⁻¹ * Real.log (1 + N * (Real.log (β / (1 - β)) / d)))) ≤ full (bits d β h0 h1) N (blank (coins d) s₀) := by
  have : Nonempty (Ways d) := ⟨(true, ⟨0, hd⟩, fun _ => true)⟩
  have h := owed_ahead (d := d) (h0 := h0) (h1 := h1) hd hβ hβ1 N (l := fun _ => 1) (k := fun _ => 0) (by simp)
  rw [lintegral_one, measure_univ, mul_one] at h
  refine le_trans (le_of_eq ?_) (h.trans (ahead_blank (measurable_of_countable _) see_chance N s₀))
  simp [owed]
end Best

/-! ### And few states more are enough -/

/-- The states: a bit for each hidden bit, and one count up to `n`. There are `2 ^ d · (2 n + 1)` of them. -/
abbrev Tally (d n : ℕ) := Bits d × Grid n

lemma tally_card (d n : ℕ) : Nat.card (Tally d n) = 2 ^ d * (2 * n + 1) := by
  rw [Nat.card_prod, Nat.card_fun, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_ofFinset, Int.card_Icc, Fintype.card_fin, Fintype.card_bool]
  congr 1; omega

section Agent
variable {d n : ℕ} {β : ℝ} {h0 : 0 ≤ β} {h1 : β ≤ 1}

def nought (n : ℕ) : Grid n := ⟨0, by simp, by simp⟩
lemma grid_le (n : ℕ) : -(n : ℤ) ≤ n := by omega

/-- One count up or down. -/
def step (c : Grid n) (o : Bool) : Grid n := Set.projIcc _ _ (grid_le n) ((c : ℤ) + if o then 1 else -1)

/-- `n` asks for each bit, one bit after the other, and then to live by what they said. This agent stands in the proof only: whoever goes by the equation needn't be like it. -/
def askAct (hd : 0 < d) (n m : ℕ) : Rule (Tally d n) (Ways d) := ⟨fun s => if h : m / n < d then (true, ⟨m / n, h⟩, s.1) else (false, ⟨0, hd⟩, s.1), measurable_of_countable _⟩

def askWr (d n m : ℕ) : Rule (Tally d n × Bool) (Tally d n) :=
  ⟨fun x => if h : m / n < d then (if (m + 1) % n = 0 then (Function.update x.1.1 ⟨m / n, h⟩ (decide (0 ≤ (step x.1.2 x.2 : ℤ))), nought n) else (x.1.1, step x.1.2 x.2)) else x.1, measurable_of_countable _⟩

/-- What a count says for the bit as it is. -/
def lead (b : Bool) (c : ℤ) : ℤ := if b then c else -c

/-- An upper side for the chance that bit `i` will be held wrong. -/
noncomputable def doubt (β : ℝ) (i m : ℕ) (hi : i < d) (x : Bits d × Tally d n) : ℝ≥0∞ :=
  if m < i * n then ENNReal.ofReal ((2 * √(β * (1 - β))) ^ n)
  else if m < i * n + n then (if |(x.2.2 : ℤ)| ≤ m - i * n then ENNReal.ofReal (√((1 - β) / β) ^ lead (x.1 ⟨i, hi⟩) x.2.2 * (2 * √(β * (1 - β))) ^ (i * n + n - m)) else ⊤)
  else if x.2.1 ⟨i, hi⟩ = x.1 ⟨i, hi⟩ then 0 else 1

lemma see_ask (w : Bits d) (i : Fin d) (x : Bits d) (F : Bool → ℝ≥0∞) : ∫⁻ o, F o ∂(bits d β h0 h1).see (w, (true, i, x)) = ENNReal.ofReal β * F (w i) + ENNReal.ofReal (1 - β) * F (!w i) := by
  change ∫⁻ o, F o ∂said β (w, (true, i, x)) = _
  simp only [said, ite_true, lintegral_add_measure, lintegral_smul_measure, lintegral_dirac, smul_eq_mul]

lemma doubt_falls (hd : 0 < d) (hn : 0 < n) (hβ : 1 / 2 < β) (hβ1 : β < 1) {i : ℕ} (hi : i < d) (m : ℕ) (w : Bits d) (s : Tally d n) :
    ∫⁻ o, doubt β i (m + 1) hi (w, (askWr d n m).1 (s, o)) ∂(bits d β h0 h1).see (w, (askAct hd n m).1 s) ≤ doubt β i m hi (w, s) := by
  have b0 : 0 < 1 - β := by linarith
  have b1 : 0 < β := by linarith
  have const : ∀ (v : ℝ≥0∞) u, ∫⁻ _, v ∂(bits d β h0 h1).see (w, u) = v := fun v u => by rw [lintegral_const, measure_univ, mul_one]
  set j := m / n with hj
  have mj : j * n ≤ m := Nat.div_mul_le_self m n
  have mj' : m < j * n + n := by have := Nat.lt_div_mul_add (a := m) hn; rwa [← hj] at this
  rcases lt_trichotomy j i with h | h | h
  · -- before
    have h2 : j * n + n ≤ i * n := by have := Nat.mul_le_mul_right n (Nat.succ_le_of_lt h); rwa [Nat.succ_mul] at this
    have now : doubt β i m hi (w, s) = ENNReal.ofReal ((2 * √(β * (1 - β))) ^ n) := by rw [doubt, ite_eq_left (by omega)]
    rw [now]
    refine (lintegral_mono fun o => ?_).trans (const _ _).le
    by_cases k : m + 1 < i * n
    · rw [doubt, ite_eq_left k]
    · have k1 : m + 1 = i * n := by omega
      have k2 : (m + 1) % n = 0 := by rw [k1]; exact Nat.mul_mod_left i n
      rw [doubt, ite_eq_right k, ite_eq_left (by omega)]
      simp only [askWr, ← hj, dite_eq_left (h.trans hi), k2, ite_true, nought]
      rw [ite_eq_left (by simp [k1])]
      have : i * n + n - (m + 1) = n := by omega
      simp [lead, this]
  · -- now
    subst h
    have now : doubt β j m hi (w, s) = if |(s.2 : ℤ)| ≤ m - j * n then ENNReal.ofReal (√((1 - β) / β) ^ lead (w ⟨j, hi⟩) s.2 * (2 * √(β * (1 - β))) ^ (j * n + n - m)) else ⊤ := by rw [doubt, ite_eq_right (by omega), ite_eq_left mj']
    rw [now]
    split_ifs with hc
    swap; · exact le_top
    set q := √((1 - β) / β) with hq
    set g := 2 * √(β * (1 - β)) with hg
    have q0 : 0 < q := Real.sqrt_pos.2 (by positivity)
    have q1 : q ≤ 1 := Real.sqrt_le_iff.2 ⟨zero_le_one, by rw [one_pow, div_le_one b1]; linarith⟩
    have g0 : 0 ≤ g := by positivity
    have bal : β * q + (1 - β) * q⁻¹ = g := by
      have e1 : β * q = √(β * (1 - β)) := by
        rw [hq, ← Real.sqrt_sq b1.le, ← Real.sqrt_mul (by positivity), Real.sqrt_sq b1.le]; congr 1; field_simp
      have e2 : (1 - β) * q⁻¹ = √(β * (1 - β)) := by
        rw [hq, ← Real.sqrt_inv, ← Real.sqrt_sq b0.le, ← Real.sqrt_mul (by positivity), Real.sqrt_sq b0.le]; congr 1; field_simp
      rw [e1, e2, hg]; ring
    set D := lead (w ⟨j, hi⟩) s.2 with hD
    obtain ⟨rem, hrem⟩ : ∃ rem, j * n + n - m = rem + 1 := ⟨j * n + n - m - 1, by omega⟩
    have act : (askAct hd n m).1 s = (true, ⟨j, hi⟩, s.1) := by simp only [askAct, ← hj, dite_eq_left hi]
    have stp : ∀ o, ((step s.2 o : Grid n) : ℤ) = (s.2 : ℤ) + if o then 1 else -1 := fun o => by
      refine congrArg Subtype.val (Set.projIcc_of_mem (grid_le n) ?_)
      have := abs_le.1 hc
      have hm : (m : ℤ) < j * n + n := by exact_mod_cast mj'
      constructor <;> split_ifs <;> linarith [this.1, this.2]
    -- each answer
    have val : ∀ o, doubt β j (m + 1) hi (w, (askWr d n m).1 (s, o)) ≤ ENNReal.ofReal (q ^ (D + if o = w ⟨j, hi⟩ then 1 else -1) * g ^ rem) := fun o => by
      have ld : lead (w ⟨j, hi⟩) ((step s.2 o : Grid n) : ℤ) = D + if o = w ⟨j, hi⟩ then 1 else -1 := by
        rw [stp, hD]; cases hw : w ⟨j, hi⟩ <;> cases o <;> simp [lead] <;> ring
      rw [← ld]
      by_cases k : (m + 1) % n = 0
      · have k1 : m + 1 = j * n + n := by
          obtain ⟨t, ht⟩ := Nat.dvd_of_mod_eq_zero k
          have a1 : j < t := by
            by_contra hh
            have := Nat.mul_le_mul_left n (not_lt.1 hh); rw [mul_comm n j] at this; omega
          have a2 : t < j + 2 := by
            by_contra hh
            have := Nat.mul_le_mul_left n (not_lt.1 hh); rw [mul_add, mul_comm n j] at this; omega
          have : t = j + 1 := by omega
          rw [ht, this]; ring
        have k2 : rem = 0 := by omega
        rw [doubt, ite_eq_right (by omega), ite_eq_right (by omega)]
        simp only [askWr, ← hj, dite_eq_left hi, k, ite_true, Function.update_self]
        split_ifs with r
        · exact zero_le
        · rw [k2, pow_zero, mul_one, ← ENNReal.ofReal_one]
          refine ENNReal.ofReal_le_ofReal ?_
          have neg : lead (w ⟨j, hi⟩) ((step s.2 o : Grid n) : ℤ) ≤ 0 := by
            cases hw : w ⟨j, hi⟩ <;> simp [hw] at r <;> simp [lead] <;> omega
          exact one_le_zpow_of_nonpos₀ q0 q1 neg
      · have k1 : m + 1 < j * n + n := by
          rcases Nat.lt_or_ge (m + 1) (j * n + n) with h | h
          · exact h
          · exact absurd (by have : m + 1 = (j + 1) * n := by rw [Nat.succ_mul]; omega
                             rw [this]; exact Nat.mul_mod_left _ _) k
        rw [doubt, ite_eq_right (by omega), ite_eq_left k1]
        simp only [askWr, ← hj, dite_eq_left hi, ite_eq_right k]
        rw [ite_eq_left (by
          rw [stp]
          refine (abs_add_le _ _).trans ?_
          have : |(if o = true then (1 : ℤ) else -1)| = 1 := by split_ifs <;> simp
          rw [this]; push_cast; linarith)]
        have : j * n + n - (m + 1) = rem := by omega
        rw [this]
    rw [act, see_ask]
    refine (add_le_add (mul_le_mul_right (val _) _) (mul_le_mul_right (val _) _)).trans (le_of_eq ?_)
    have ne : (!w ⟨j, hi⟩) ≠ w ⟨j, hi⟩ := by simp
    rw [ite_eq_left rfl, ite_eq_right ne, ← ENNReal.ofReal_mul b1.le, ← ENNReal.ofReal_mul b0.le, ← ENNReal.ofReal_add (by positivity) (by positivity), hrem]
    congr 1
    rw [zpow_add₀ q0.ne', zpow_add₀ q0.ne', zpow_one, zpow_neg_one, pow_succ, ← bal]; ring
  · -- after
    have h2 : i * n + n ≤ j * n := by have := Nat.mul_le_mul_right n (Nat.succ_le_of_lt h); rwa [Nat.succ_mul] at this
    have now : doubt β i m hi (w, s) = if s.1 ⟨i, hi⟩ = w ⟨i, hi⟩ then 0 else 1 := by rw [doubt, ite_eq_right (by omega), ite_eq_right (by omega)]
    rw [now]
    refine (lintegral_mono fun o => ?_).trans (const _ _).le
    rw [doubt, ite_eq_right (by omega), ite_eq_right (by omega)]
    have : ((askWr d n m).1 (s, o)).1 ⟨i, hi⟩ = s.1 ⟨i, hi⟩ := by
      simp only [askWr, ← hj]
      split_ifs with a b
      · exact Function.update_of_ne (fun hh => by have := congrArg Fin.val hh; simp only at this; omega) _ _
      · rfl
      · rfl
    rw [this]

lemma doubt_first (hn : 0 < n) {i : ℕ} (hi : i < d) (w b : Bits d) : doubt β i 0 hi (w, (b, nought n)) = ENNReal.ofReal ((2 * √(β * (1 - β))) ^ n) := by
  rw [doubt]
  split_ifs with a b c
  · rfl
  · have : i * n = 0 := by omega
    simp [nought, lead, this]
  · exfalso; apply c
    have : i * n = 0 := by omega
    have : (i : ℤ) * n = 0 := by exact_mod_cast this
    simp [nought, this]
  · exfalso; omega
  · exfalso; omega

/-- What that agent loses. -/
theorem ask_loses (hd : 0 < d) (hn : 0 < n) (hβ : 1 / 2 < β) (hβ1 : β < 1) (N : ℕ) :
    loses (bits d β h0 h1) (blank (coins d) ((fun _ => true, nought n) : Tally d n)) (askAct hd n) (askWr d n) N ≤ (d * n : ℕ) + N * ENNReal.ofReal ((2 * √(β * (1 - β))) ^ n) := by
  set μ := blank (coins d) ((fun _ => true, nought n) : Tally d n) with hμ
  have ip : IsProbabilityMeasure μ := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  set g := ENNReal.ofReal ((2 * √(β * (1 - β))) ^ n) with hg
  have mD : ∀ i m (hi : i < d), Measurable (doubt (n := n) β i m hi) := fun i m hi => measurable_of_countable _
  have low : ∀ i (hi : i < d) m, ∫⁻ x, doubt β i m hi x ∂lived (bits d β h0 h1) μ (askAct hd n) (askWr d n) m ≤ g := fun i hi m => by
    induction m with
    | zero =>
      rw [lived, hμ, blank, lintegral_map (mD _ _ _) (by fun_prop)]
      simp only [doubt_first hn hi]
      rw [lintegral_const, measure_univ, mul_one]
    | succ m ih =>
      have m3 : Measurable fun x : Bits d × (Tally d n × Bool) => doubt β i (m + 1) hi (x.1, (askWr d n m).1 x.2) := (mD i (m + 1) hi).comp (left_meas (askWr d n m))
      rw [lived, lint_left _ _ (mD _ _ _), lint_told _ _ m3]
      refine le_trans (lintegral_mono fun x => ?_) ih
      obtain ⟨w, s⟩ := x
      exact doubt_falls (h0 := h0) (h1 := h1) hd hn hβ hβ1 hi m w s
  have each : ∀ m, lacks (bits d β h0 h1) (lived (bits d β h0 h1) μ (askAct hd n) (askWr d n) m) (askAct hd n m) ≤ (if m < d * n then 1 else 0) + g := fun m => by
    by_cases k : m < d * n
    · have k' : m / n < d := Nat.div_lt_of_lt_mul (by rwa [mul_comm])
      rw [ite_eq_left k]
      refine le_trans (le_of_eq ?_) le_self_add
      rw [lacks]
      simp only [bits, askAct, dite_eq_left k', ite_true]
      rw [lintegral_const, measure_univ, mul_one]
    · have k' : ¬ m / n < d := by rw [Nat.div_lt_iff_lt_mul hn]; exact k
      rw [ite_eq_right k, zero_add, lacks]
      simp only [bits, askAct, dite_eq_right k', Bool.false_eq_true, ite_false, wrong]
      have m1 : ∀ j : Fin d, Measurable fun x : Bits d × Tally d n => if x.2.1 j = x.1 j then (0 : ℝ≥0∞) else 1 := fun j => measurable_of_countable _
      have m2 : Measurable fun x : Bits d × Tally d n => ∑ j, if x.2.1 j = x.1 j then (0 : ℝ≥0∞) else 1 := Finset.measurable_sum _ fun j _ => m1 j
      rw [lintegral_const_mul _ m2, lintegral_finsetSum _ fun j _ => m1 j]
      have d0 : (d : ℝ≥0∞) ≠ 0 := by exact_mod_cast hd.ne'
      calc _ ≤ (d : ℝ≥0∞)⁻¹ * ∑ _j : Fin d, g := by
            refine mul_le_mul_right (sum_le_sum fun j _ => le_trans (le_of_eq (lintegral_congr fun x => ?_)) (low j.1 j.2 m)) _
            have : j.1 * n + n ≤ d * n := by have := Nat.mul_le_mul_right n (Nat.succ_le_of_lt j.2); rwa [Nat.succ_mul] at this
            have e : doubt β j.1 m j.2 x = if x.2.1 j = x.1 j then 0 else 1 := by rw [doubt, ite_eq_right (by omega), ite_eq_right (by omega)]
            exact e.symm
        _ = g := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc, ENNReal.inv_mul_cancel d0 (ENNReal.natCast_ne_top _), one_mul]
  rw [loses]
  refine (sum_le_sum fun m _ => each m).trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
  refine add_le_add ?_ le_rfl
  rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
  have h : (filter (fun m => m < d * n) (range N)).card ≤ d * n := (card_le_card (t := range (d * n)) (fun m hm => mem_range.2 (mem_filter.1 hm).2)).trans_eq (card_range _)
  exact Nat.cast_le.2 h
end Agent

/-! ### Both sides -/

/-- `log r`, what one answer tells: the log of the odds of a right one. -/
noncomputable def tells (β : ℝ) : ℝ := Real.log (β / (1 - β))
/-- What one answer takes off the doubt when they are counted: `log (1 / (2 √(β (1 - β))))`. -/
noncomputable def takes (β : ℝ) : ℝ := -Real.log (2 * √(β * (1 - β)))
/-- `log (1 + N log r / d)`. -/
noncomputable def span (β : ℝ) (d N : ℕ) : ℝ := Real.log (1 + N * (tells β / d))
/-- How far one count must go. -/
noncomputable def upTo (β : ℝ) (d N : ℕ) : ℕ := ⌈span β d N / takes β⌉₊
/-- A number for the body, of `β` alone. -/
noncomputable def slack (β : ℝ) : ℝ := 2 + 2 * tells β + 2 * tells β / takes β

section Both
variable {d : ℕ} {β : ℝ} {h0 : 0 ≤ β} {h1 : β ≤ 1}

lemma tells_pos (hβ : 1 / 2 < β) (hβ1 : β < 1) : 0 < tells β := Real.log_pos (by rw [one_lt_div (by linarith)]; linarith)

lemma takes_pos (hβ : 1 / 2 < β) (hβ1 : β < 1) : 0 < takes β := by
  have b0 : 0 < 1 - β := by linarith
  have : 2 * √(β * (1 - β)) < 1 := by
    have h : √(β * (1 - β)) < 1 / 2 := by
      rw [Real.sqrt_lt' (by norm_num)]; nlinarith [sq_pos_of_pos (by linarith : 0 < β - 1 / 2)]
    linarith
  exact neg_pos.2 (Real.log_neg (by have : 0 < β * (1 - β) := by nlinarith
                                    have := Real.sqrt_pos.2 this
                                    linarith) this)

/-- **The best agent loses about `d · log (N / d)`, and one on `2 ^ d (2 upTo + 1)` states does as well but for a factor of `β` alone.** So `d + log₂ (2 upTo + 1)` bits are enough: one for each hidden bit, and `log log N` for the count. -/
theorem tally_enough (hd : 0 < d) (hβ : 1 / 2 < β) (hβ1 : β < 1) {N : ℕ} (hN : 1 ≤ span β d N) :
    ∃ act wr, loses (bits d β h0 h1) (blank (coins d) ((fun _ => true, nought _) : Tally d (upTo β d N))) act wr N ≤ ENNReal.ofReal (slack β) * full (bits d β h0 h1) N (blank (coins d) ((fun _ => true, nought _) : Tally d (upTo β d N))) := by
  have t0 := tells_pos hβ hβ1
  have k0 := takes_pos hβ hβ1
  have d0 : (0 : ℝ) < d := by exact_mod_cast hd
  set X := span β d N with hX
  set n := upTo β d N with hn
  have n0 : 0 < n := Nat.ceil_pos.2 (by positivity)
  refine ⟨askAct hd n, askWr d n, (ask_loses hd n0 hβ hβ1 N).trans (le_trans ?_ (mul_le_mul_right (best_least _ hd hβ hβ1 N) _))⟩
  have s0 : 0 ≤ slack β := by unfold slack; positivity
  have g0 : 0 < 2 * √(β * (1 - β)) := by
    have : 0 < β * (1 - β) := by nlinarith
    have := Real.sqrt_pos.2 this
    positivity
  have g1 : (2 * √(β * (1 - β))) ^ n = Real.exp (-(n * takes β)) := by
    rw [takes, mul_neg, neg_neg, Real.exp_natCast_mul, Real.exp_log g0]
  have n1 : X ≤ n * takes β := by rw [← div_le_iff₀ k0]; exact Nat.le_ceil _
  have n2 : (n : ℝ) ≤ X / takes β + 1 := (Nat.ceil_lt_add_one (by positivity)).le
  have a0 : 0 < 1 + N * (tells β / d) := by positivity
  have rest : N * (2 * √(β * (1 - β))) ^ n ≤ d / tells β := by
    rw [g1]
    calc _ ≤ N * Real.exp (-X) := by gcongr
      _ = N / (1 + N * (tells β / d)) := by rw [Real.exp_neg, hX, span, Real.exp_log a0]; rfl
      _ ≤ _ := by
          rw [div_le_div_iff₀ a0 t0]
          have : d * (1 + N * (tells β / d)) = d + N * tells β := by field_simp
          rw [this]; linarith
  have e1 : ((d * n : ℕ) : ℝ≥0∞) + N * ENNReal.ofReal ((2 * √(β * (1 - β))) ^ n) = ENNReal.ofReal (d * n + N * (2 * √(β * (1 - β))) ^ n) := by
    rw [ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (Nat.cast_nonneg N), ENNReal.ofReal_natCast, ← Nat.cast_mul, ENNReal.ofReal_natCast]
  rw [e1, ← ENNReal.ofReal_mul s0]
  refine ENNReal.ofReal_le_ofReal ?_
  change _ ≤ slack β * (d * ((2 * tells β)⁻¹ * X))
  have e2 : slack β * (d * ((2 * tells β)⁻¹ * X)) = d * (X / takes β) + d * X + d / tells β * X := by unfold slack; field_simp; ring
  rw [e2]
  have : d / tells β ≤ d / tells β * X := le_mul_of_one_le_right (by positivity) hN
  nlinarith [mul_le_mul_of_nonneg_left n2 d0.le, mul_le_mul_of_nonneg_left hN d0.le]

/-- **From both sides, in one body.** With `2 ^ d (2 upTo + 1)` states whoever goes by the equation for states is within one log of ANY agent with the whole record; with no more than `exp (d / 8)` states every agent loses a quarter of all episodes. -/
theorem both_sides (hd : 2 ≤ d) (hβ : 1 / 2 < β) (hβ1 : β < 1) {N : ℕ} (hN : 1 ≤ span β d N) :
    (∀ (C : Says (Bits d) (Tally d (upTo β d N))), Solves (bits d β h0 h1) Set.univ C → ∀ (z : ℕ → ℝ≥0∞), (∀ m, 0 < z m) → ∀ act wr,
      ∀ [IsProbabilityMeasure (blank (coins d) ((fun _ => true, nought _) : Tally d (upTo β d N)))], Goes (bits d β h0 h1) Set.univ C z (blank (coins d) ((fun _ => true, nought _) : Tally d (upTo β d N))) act wr →
      loses (bits d β h0 h1) (blank (coins d) ((fun _ => true, nought _) : Tally d (upTo β d N))) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (slack β) * full (bits d β h0 h1) N (blank (coins d) ((fun _ => true, nought _) : Tally d (upTo β d N)))) + ∑ m ∈ range N, 2 * z m) ∧
    ∀ (S : Type) [MeasurableSpace S] [Fintype S] [MeasurableSingletonClass S], (Fintype.card S : ℝ) ≤ Real.exp (d / 8) → ∀ (s₀ : S) act wr, N * ENNReal.ofReal (1 / 4) ≤ loses (bits d β h0 h1) (blank (coins d) s₀) act wr N := by
  refine ⟨fun C hC z hz act wr _ h => ?_, fun S _ _ _ hS s₀ act wr => few_fail hd hS s₀ act wr N⟩
  obtain ⟨act', wr', h'⟩ := tally_enough (h0 := h0) (h1 := h1) (by omega : 0 < d) hβ hβ1 hN
  exact by_one hC hz h h'
end Both

end EnoughBits
end Bamdp

#print axioms Bamdp.EnoughBits.by_one
#print axioms Bamdp.EnoughBits.ahead_le
#print axioms Bamdp.EnoughBits.ahead_full
#print axioms Bamdp.EnoughBits.ahead_blank
#print axioms Bamdp.EnoughBits.claims
#print axioms Bamdp.EnoughBits.grid_card
#print axioms Bamdp.EnoughBits.numbers
#print axioms Bamdp.EnoughBits.normal_density
#print axioms Bamdp.EnoughBits.normal_tail
#print axioms Bamdp.EnoughBits.normal_numbers
#print axioms Bamdp.EnoughBits.normal_bits
#print axioms Bamdp.EnoughBits.normal_near
#print axioms Bamdp.EnoughBits.few_cert
#print axioms Bamdp.EnoughBits.few_fail
#print axioms Bamdp.EnoughBits.owed_ahead
#print axioms Bamdp.EnoughBits.best_least
#print axioms Bamdp.EnoughBits.tally_card
#print axioms Bamdp.EnoughBits.doubt_falls
#print axioms Bamdp.EnoughBits.ask_loses
#print axioms Bamdp.EnoughBits.tally_enough
#print axioms Bamdp.EnoughBits.both_sides
