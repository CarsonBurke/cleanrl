import BamdpOwnForecast

/-!
# A whole life on any memory

`BamdpOwnForecast.one_state` is of one state and one episode. Here is the life.

* `any_state`: at any law of world and state there is a measurable rule BY THE STATE that loses no more than `lam` times the squared error of its own forecast along the path it lives, and `owes`.
* `whoever`: so does whoever takes the least of `loss - lam * own error`, up to its slack.
* `any_memory`: over a life, for ANY writes, there are ways by the state with which `N` episodes lose no more than `lam` times what the forecasts are wrong by along that same life, and `N * owes`.
* `by_equation`: if one way of writing keeps that error within `E` whatever the acts, then whoever goes by the one equation on those states is within a log of it.
* `root`: at the best price and with no misfit that is `M √(N E (1 + 2 K H (2 + H b²)) / 2)`: `K` keys, `H` acts, `b` the most a forecast is off by in widths of the chance.

What is not here:

* a way to work it out. The rules are chosen by means under the true law of the world given the state, and the critic of `by_equation` reads that law. A real agent has only a claim of its own error.
* a bound on `E`. It is a hypothesis, and in `by_equation` it must hold whatever the acts.
* nearness to the Bayes optimum. This bounds the loss beside an agent that knows the world, and goes as the root of `N`.
* a price that needn't be set. `lam` is free, and its best value hangs on `N` and `E`.
* a life without episodes, or uncountably many ways.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnMemory
open OneLineMemory OneEquation OwnForecast

universe v
variable {W U : Type*} {O S : Type v} {ι d k : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [Fintype ι] [Fintype d] [Fintype k]

/-- **A memory and what is told from it.** `B` is any body, its moves unknown as well as its pay. From the state `s` the agent is told a path `tale (s, u)` for each way `u`; `e s` is how far that is off, act by act, in widths of the chance. The same keys `φ s` go with a state, but for `ζ` an act. Nothing is asked of how the state came about, or that the forecast is a good one. -/
structure Told (B : Body W U O) (S ι d k : Type*) [MeasurableSpace S] [Fintype ι] [Fintype d] [Fintype k] (M b ζ : ℝ) where
  pay : U × O → ℝ
  best : W → U
  tale : Kernel (S × U) O
  markov : IsMarkovKernel tale
  e : S → W → ι → U × O → d → ℝ
  A : S → W → Matrix d k ℝ
  φ : S → ι → U × O → k → ℝ
  C : ℝ
  D : ℝ
  mpay : Measurable pay
  pay0 : ∀ x, 0 ≤ pay x
  pay1 : ∀ x, pay x ≤ M
  mbest : Measurable best
  /-- What is lost is what the best way of the world earns more. -/
  lack : ∀ w u, B.lack (w, u) = ENNReal.ofReal (earns B.see pay w (best w) - earns B.see pay w u)
  top : ∀ w u, earns B.see pay w u ≤ earns B.see pay w (best w)
  tells : ∀ s, Tells B.see (tale.comap (fun u => (s, u)) (by fun_prop)) pay M (e s)
  me : ∀ i r, Measurable fun x : (S × W) × (U × O) => e x.1.1 x.1.2 i x.2 r
  he : ∀ s w i x, OwnForecast.sq (e s w i x) ≤ b ^ 2
  mφ : ∀ s i a, Measurable fun x => φ s i x a
  hφ : ∀ s i x a, |φ s i x a| ≤ C
  mA : ∀ s i a, Measurable fun w => A s w i a
  hA : ∀ s w i a, |A s w i a| ≤ D
  fit : ∀ s w i x, len (e s w i x - A s w *ᵥ φ s i x) ≤ ζ

variable {B : Body W U O} {M b ζ : ℝ} (T : Told B S ι d k M b ζ)

/-- How wrong the memory's forecast is along the path that is lived, squared, for a rule `u` at the law `μ` of world and state. -/
noncomputable def errs (μ : Measure (W × S)) (u : Rule S U) : ℝ≥0∞ := ∫⁻ x, ENNReal.ofReal (off B.see (T.e x.2) x.1 (u.1 x.2)) ∂μ

include T in
lemma off_meas : Measurable fun x : (S × W) × U => off B.see (T.e x.1.1) x.1.2 x.2 := by
  have h : Measurable fun q : ((S × W) × U) × O => ∑ i, OwnForecast.sq (T.e q.1.1.1 q.1.1.2 i (q.1.2, q.2)) := Finset.measurable_sum _ fun i _ => sq_meas fun r => (T.me i r).comp (f := fun q : ((S × W) × U) × O => (q.1.1, (q.1.2, q.2))) (by fun_prop)
  exact (StronglyMeasurable.integral_kernel_prod_right' (κ := B.see.comap (fun x : (S × W) × U => (x.1.2, x.2)) (by fun_prop)) h.stronglyMeasurable).measurable

lemma earns_bdd (w : W) (u : U) : |earns B.see T.pay w u| ≤ M := mean_le _ (fun o => T.pay (u, o)) _ fun o => by rw [abs_of_nonneg (T.pay0 _)]; exact T.pay1 _
lemma earns_meas : Measurable fun x : W × U => earns B.see T.pay x.1 x.2 :=
  (StronglyMeasurable.integral_kernel_prod_right' (κ := B.see) (f := fun q : (W × U) × O => T.pay (q.1.2, q.2)) (T.mpay.comp (by fun_prop)).stronglyMeasurable).measurable
lemma off_nonneg (s : S) (w : W) (u : U) : 0 ≤ off B.see (T.e s) w u := integral_nonneg fun _ => sum_nonneg fun _ _ => sq_nonneg' _
lemma off_bdd (s : S) (w : W) (u : U) : |off B.see (T.e s) w u| ≤ Fintype.card ι * b ^ 2 := mean_le _ (fun o => ∑ i, OwnForecast.sq (T.e s w i (u, o))) _ fun o => by
  rw [abs_of_nonneg (sum_nonneg fun _ _ => sq_nonneg' _)]; exact (sum_le_sum fun i _ => T.he s w i (u, o)).trans (le_of_eq (by rw [sum_const, card_univ, nsmul_eq_mul]))

variable [DecidableEq k] [Nonempty ι]

/-- At one state, for any law of the worlds: `one_state` in the units of a `Body`. -/
lemma at_state (M0 : 0 < M) (b0 : 0 < b) (ζ0 : 0 ≤ ζ) {lam : ℝ} (l0 : 0 < lam) (s : S) (ν : Measure W) [IsProbabilityMeasure ν] :
    ∃ u, ∫⁻ w, B.lack (w, u) ∂ν ≤ ENNReal.ofReal lam * ∫⁻ w, ENNReal.ofReal (off B.see (T.e s) w u) ∂ν + ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam) := by
  have := T.markov
  obtain ⟨u, hu⟩ := one_state ν (T.tells s) T.mpay T.pay0 T.pay1 M0 (fun i r => (T.me i r).comp (f := fun x : W × (U × O) => ((s, x.1), x.2)) (by fun_prop)) (T.he s) b0 (T.mφ s) (T.hφ s) (T.mA s) (T.hA s) ζ0 (T.fit s) T.mbest l0
  refine ⟨u, ?_⟩
  have m1 : Measurable fun w => earns B.see T.pay w (T.best w) - earns B.see T.pay w u := ((earns_meas T).comp (f := fun w => (w, T.best w)) (by have := T.mbest; fun_prop)).sub ((earns_meas T).comp (f := fun w => (w, u)) (by fun_prop))
  have m2 : Measurable fun w => off B.see (T.e s) w u := (off_meas T).comp (f := fun w => ((s, w), u)) (by fun_prop)
  have i1 : Integrable (fun w => earns B.see T.pay w (T.best w) - earns B.see T.pay w u) ν := tame m1 (C := M + M) fun w => (abs_sub _ _).trans (add_le_add (earns_bdd T _ _) (earns_bdd T _ _))
  have i2 : Integrable (fun w => off B.see (T.e s) w u) ν := tame m2 fun w => off_bdd T _ _ _
  simp_rw [T.lack]
  rw [← ofReal_integral_eq_lintegral_ofReal i1 (.of_forall fun w => sub_nonneg.2 (T.top _ _)), ← ofReal_integral_eq_lintegral_ofReal i2 (.of_forall fun w => off_nonneg T _ _ _), ← ENNReal.ofReal_mul l0.le]
  exact (ENNReal.ofReal_le_ofReal hu).trans ENNReal.ofReal_add_le

variable [StandardBorelSpace W] [Nonempty W] [Countable U] [MeasurableSingletonClass U]

omit [Countable U] [MeasurableSingletonClass U] [DecidableEq k] [Nonempty ι] [MeasurableSpace U] [MeasurableSpace O] [Fintype ι] [Fintype d] [Fintype k] in
/-- The law of the world given the state. -/
lemma given (μ : Measure (W × S)) [IsProbabilityMeasure μ] : ∃ κ : Kernel S W, IsMarkovKernel κ ∧ ∀ F : W × S → ℝ≥0∞, Measurable F → ∫⁻ x, F x ∂μ = ∫⁻ s, ∫⁻ w, F (w, s) ∂κ s ∂μ.map Prod.snd := by
  refine ⟨condDistrib Prod.fst Prod.snd μ, inferInstance, fun F hF => ?_⟩
  have h := compProd_map_condDistrib (μ := μ) (X := Prod.snd) (Y := Prod.fst) measurable_snd.aemeasurable
  have mG : Measurable fun x : S × W => F (x.2, x.1) := hF.comp measurable_swap
  have h2 : ∫⁻ x, F (x.2, x.1) ∂(μ.map Prod.snd ⊗ₘ condDistrib Prod.fst Prod.snd μ) = ∫⁻ x, F x ∂μ := by rw [h measurable_fst.aemeasurable, lintegral_map mG (by fun_prop)]
  rw [← h2, Measure.lintegral_compProd mG]

/-- Of countably many ways the first that will do is a measurable choice. -/
lemma first {S : Type*} [MeasurableSpace S] {f g : ℕ → S → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) (hg : ∀ n, Measurable (g n)) (h : ∀ s, ∃ n, f n s ≤ g n s) : ∃ c : S → ℕ, Measurable c ∧ ∀ s, f (c s) s ≤ g (c s) s := by
  classical
  exact ⟨fun s => Nat.find (h s), measurable_find h fun n => measurableSet_le (hf n) (hg n), fun s => Nat.find_spec (h s)⟩

/-- **Any memory.** At any law of world and state there is a rule by the state alone that loses no more than what its own forecast is wrong by on the path it lives, and what is owed. -/
theorem any_state (M0 : 0 < M) (b0 : 0 < b) (ζ0 : 0 ≤ ζ) {lam : ℝ} (l0 : 0 < lam) (μ : Measure (W × S)) [IsProbabilityMeasure μ] :
    ∃ u : Rule S U, lacks B μ u ≤ ENNReal.ofReal lam * errs T μ u + ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam) := by
  have : Nonempty U := ⟨T.best (Classical.arbitrary W)⟩
  obtain ⟨g, hg⟩ := exists_surjective_nat U
  obtain ⟨κ, _, hμ⟩ := given μ
  have mo : Measurable fun q : (S × W) × U => ENNReal.ofReal (off B.see (T.e q.1.1) q.1.2 q.2) := (off_meas T).ennreal_ofReal
  have ml : ∀ n, Measurable fun s => ∫⁻ w, B.lack (w, g n) ∂κ s := fun n => Measurable.lintegral_kernel (B.meas.comp (f := fun w => (w, g n)) (by fun_prop))
  have mr : ∀ n, Measurable fun s => ENNReal.ofReal lam * ∫⁻ w, ENNReal.ofReal (off B.see (T.e s) w (g n)) ∂κ s + ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam) := fun n =>
    ((Measurable.lintegral_kernel_prod_right' (κ := κ) (f := fun q : S × W => ENNReal.ofReal (off B.see (T.e q.1) q.2 (g n))) (mo.comp (f := fun q : S × W => (q, g n)) (by fun_prop))).const_mul _).add_const _
  obtain ⟨c, mc, hc⟩ := first ml mr fun s => by
    obtain ⟨u, hu⟩ := at_state T M0 b0 ζ0 l0 s (κ s); obtain ⟨n, rfl⟩ := hg u; exact ⟨n, hu⟩
  have mu : Measurable fun s => g (c s) := (measurable_of_countable g).comp mc
  refine ⟨⟨fun s => g (c s), mu⟩, ?_⟩
  have h1 := hμ (fun x => B.lack (x.1, g (c x.2))) (B.meas.comp (by fun_prop))
  have mF : Measurable fun x : W × S => ENNReal.ofReal (off B.see (T.e x.2) x.1 (g (c x.2))) := mo.comp (f := fun x : W × S => ((x.2, x.1), g (c x.2))) (by fun_prop)
  have h2 := hμ _ mF
  have : IsProbabilityMeasure (μ.map Prod.snd) := (Measure.isProbabilityMeasure_map_iff measurable_snd.aemeasurable).2 inferInstance
  have mI : Measurable fun s => ∫⁻ w, ENNReal.ofReal (off B.see (T.e s) w (g (c s))) ∂κ s := Measurable.lintegral_kernel_prod_right' (κ := κ) (f := fun q : S × W => ENNReal.ofReal (off B.see (T.e q.1) q.2 (g (c q.1)))) (mo.comp (f := fun q : S × W => (q, g (c q.1))) (by fun_prop))
  change ∫⁻ x, B.lack (x.1, g (c x.2)) ∂μ ≤ ENNReal.ofReal lam * ∫⁻ x, ENNReal.ofReal (off B.see (T.e x.2) x.1 (g (c x.2))) ∂μ + _
  rw [h1, h2, ← lintegral_const_mul _ mI]
  refine (lintegral_mono hc).trans (le_of_eq ?_)
  rw [lintegral_add_right _ measurable_const]; simp

/-- **Whoever takes the least of `loss - lam · own error`** is owed no more, but for the slack `z`. -/
theorem whoever (M0 : 0 < M) (b0 : 0 < b) (ζ0 : 0 ≤ ζ) {lam : ℝ} (l0 : 0 < lam) (μ : Measure (W × S)) [IsProbabilityMeasure μ] {u : Rule S U} {z : ℝ≥0∞}
    (hu : ∀ u', lacks B μ u + ENNReal.ofReal lam * errs T μ u' ≤ lacks B μ u' + ENNReal.ofReal lam * errs T μ u + z) :
    lacks B μ u ≤ ENNReal.ofReal lam * errs T μ u + ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam) + z := by
  obtain ⟨u', h⟩ := any_state T M0 b0 ζ0 l0 μ
  have fin : ENNReal.ofReal lam * errs T μ u' ≠ ⊤ := by
    refine ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ne_top_of_le_ne_top (b := ENNReal.ofReal (Fintype.card ι * b ^ 2)) ENNReal.ofReal_ne_top ?_)
    refine (lintegral_mono fun x => ENNReal.ofReal_le_ofReal ((le_abs_self _).trans (off_bdd T _ _ _))).trans (by simp)
  refine (ENNReal.add_le_add_iff_right fin).1 ((hu u').trans ?_)
  calc _ ≤ (ENNReal.ofReal lam * errs T μ u' + ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam)) + ENNReal.ofReal lam * errs T μ u + z := by gcongr
    _ = _ := by ring

/-- What the forecast is wrong by along a life. -/
noncomputable def astray (μ : Measure (W × S)) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (N : ℕ) : ℝ≥0∞ := ∑ m ∈ range N, errs T (lived B μ act wr m) (act m)

/-- **A whole life on any memory.** Whatever is written, and whatever is told from it: there are ways by the state that lose no more, in `N` episodes, than `lam` times what the forecasts are wrong by along THAT life, and `N` times what is owed. -/
theorem any_memory (M0 : 0 < M) (b0 : 0 < b) (ζ0 : 0 ≤ ζ) {lam : ℝ} (l0 : 0 < lam) (μ : Measure (W × S)) [h : IsProbabilityMeasure μ] (wr : ℕ → Rule (S × O) S) :
    ∃ act, ∀ N, loses B μ act wr N ≤ ENNReal.ofReal lam * astray T μ act wr N + N * ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam) := by
  choose pick hpick using fun p : {ν : Measure (W × S) // IsProbabilityMeasure ν} => (letI := p.2; any_state T M0 b0 ζ0 l0 p.1)
  let law : ℕ → {ν : Measure (W × S) // IsProbabilityMeasure ν} := fun m => Nat.rec ⟨μ, h⟩ (fun m p => ⟨left (told B p.1 (pick p)) (wr m), by have := p.2; infer_instance⟩) m
  have hl : ∀ m, lived B μ (fun m => pick (law m)) wr m = (law m).1 := fun m => by
    induction m with
    | zero => rfl
    | succ m ih => rw [lived, ih]
  refine ⟨fun m => pick (law m), fun N => ?_⟩
  unfold loses astray
  rw [mul_sum]
  refine (sum_le_sum fun m _ => (by rw [hl]; exact hpick (law m) :
    lacks B (lived B μ (fun m => pick (law m)) wr m) (pick (law m)) ≤ ENNReal.ofReal lam * errs T (lived B μ (fun m => pick (law m)) wr m) (pick (law m)) + ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam))).trans (le_of_eq ?_)
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]

/-- **With the one equation.** If ONE way of writing keeps the forecasts within `E` in all, whatever the acts, then whoever goes by the one equation for these states is within `3 (1 + 2 (1 + log N))` of `lam E + N · owes`. The moves need not be known, and the agent is told nothing of the writes that would do. But the critic `C` is of the law of world and state together, as it is throughout `BamdpOneEquation`: this says what going by that equation is worth, not how to work it out. -/
theorem by_equation (M0 : 0 < M) (b0 : 0 < b) (ζ0 : 0 ≤ ζ) {lam : ℝ} (l0 : 0 < lam) {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] {C : Says W S} (hC : Solves B Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m)
    {act : ℕ → Rule S U} {wr : ℕ → Rule (S × O) S} (h : Goes B Set.univ C z (blank π s₀) act wr) {wr' : ℕ → Rule (S × O) S} {N : ℕ} {E : ℝ≥0∞} (hE : ∀ act', astray T (blank π s₀) act' wr' N ≤ E) :
    loses B (blank π s₀) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal lam * E + N * ENNReal.ofReal (owes (Fintype.card k) (Fintype.card ι) M b ζ lam)) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨act', h'⟩ := any_memory T M0 b0 ζ0 l0 (blank π s₀) wr'
  exact EnoughBits.by_one hC hz h ((h' N).trans (by gcongr; exact hE act'))

omit [DecidableEq k] [Nonempty ι] [StandardBorelSpace W] [Nonempty W] [Countable U] [MeasurableSingletonClass U] in
/-- The price at its best, where the keys say all: `M √(N E (1 + 2 K H (2 + H b²)) / 2)`. -/
theorem root {K H M b E : ℝ} (M0 : 0 < M) (K0 : 0 ≤ K) (H0 : 0 ≤ H) (hE : 0 < E) {N : ℕ} (hN : 0 < N) :
    ∃ lam, 0 < lam ∧ lam * E + N * owes K H M b 0 lam = M * √(N * E * (1 + 2 * K * H * (2 + H * b ^ 2)) / 2) := by
  set c := 1 + 2 * K * H * (2 + H * b ^ 2) with hc
  have c0 : 0 < c := by positivity
  have n0 : (0 : ℝ) < N := by exact_mod_cast hN
  set r := √(N * E * c / 2) with hr
  have r0 : 0 < r := Real.sqrt_pos.2 (by positivity)
  have r2 : r ^ 2 = N * E * c / 2 := Real.sq_sqrt (by positivity)
  refine ⟨M * r / (2 * E), by positivity, ?_⟩
  unfold owes; rw [← hc]; field_simp; nlinarith

end OwnMemory
end Bamdp
#print axioms Bamdp.OwnMemory.whoever
#print axioms Bamdp.OwnMemory.by_equation
#print axioms Bamdp.OwnMemory.root
