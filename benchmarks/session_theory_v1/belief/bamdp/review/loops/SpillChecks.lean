import BamdpSpill

/-!
# Checks of `BamdpSpill`

* `must_go_still`: `must_go` for worlds whose laws do not count. There `n` is built into the world: until `D` was done `n` times nothing at all differs. Here each act of `D` may tell a little: what follows it is at most `1 / ρ` times likelier in the one world than in the other. `n` then comes out of `ρ` and `δ`: about `log (1 / δ) / log (1 / ρ)`.
* `cap`: the `σ` of `all_at_once` is at most the `C` of `no_better`. With `m` ways that each need a part of their own, `σ ≤ 1 / m`, and the number of ways is back.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
namespace Bamdp
namespace WholeLife
namespace SpillChecks
open Spill
universe u

section Teach
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q q₀ : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (q₀ t)] [∀ t, IsMarkovKernel (π t)]
  {D : ∀ t, Set ((Θ × Past S A O t) × A)}

/-- One life against the other, each act of `D` discounted by `ρ`. -/
lemma weighed (hD : ∀ t, MeasurableSet (D t)) {ρ : ℝ≥0∞} (off : ∀ t y, y ∉ D t → q t y = q₀ t y) (on : ∀ t, ∀ y ∈ D t, ρ • q t y ≤ q₀ t y) : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, ρ ^ seen D t x * f x ∂life μ q π t ≤ ∫⁻ x, f x ∂life μ q₀ π t
  | 0, f, _ => by simp [seen, life]
  | t + 1, f, hf => by
    classical
    have mp : ∀ t, Measurable fun x : Θ × Past S A O t => ρ ^ seen D t x := fun t => (measurable_from_top (f := fun n : ℕ => ρ ^ n)).comp (seen_meas hD t)
    rw [lint_succ t (f := fun x => ρ ^ seen D (t + 1) x * f x) ((mp (t + 1)).mul hf), lint_succ t hf]
    refine le_trans (lintegral_mono fun x => ?_) (weighed hD off on t (inner_meas' t (inner_meas (q := q₀) t hf)))
    have mo : ∀ a, Measurable fun o => f (x.1, (x.2, (a, o))) := fun a => hf.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
    have mi : Measurable fun a => ∫⁻ o, f (x.1, (x.2, (a, o))) ∂q₀ t (x, a) := (inner_meas (q := q₀) t hf).comp measurable_prodMk_left
    rw [← lintegral_const_mul _ mi]
    refine lintegral_mono fun a => ?_
    beta_reduce
    by_cases h : (x, a) ∈ D t
    · have e : ∀ o, ρ ^ seen D (t + 1) (x.1, (x.2, (a, o))) = ρ ^ seen D t x * ρ := fun o => by
        rw [seen, ite_eq_left (show ((x.1, x.2), a) ∈ D t from h), pow_succ]
      simp only [e, mul_assoc]
      rw [lintegral_const_mul _ ((mo a).const_mul ρ), lintegral_const_mul _ (mo a)]
      gcongr
      calc _ = ∫⁻ o, f (x.1, (x.2, (a, o))) ∂(ρ • q t (x, a)) := by rw [lintegral_smul_measure, smul_eq_mul]
        _ ≤ _ := lintegral_mono' (on t _ h) le_rfl
    · have e : ∀ o, ρ ^ seen D (t + 1) (x.1, (x.2, (a, o))) = ρ ^ seen D t x := fun o => by
        rw [seen, ite_eq_right (show ((x.1, x.2), a) ∉ D t from h), add_zero]
      simp only [e]
      rw [lintegral_const_mul _ (mo a), off t _ h]

/-- **Who teaches must go there, in worlds that do not count.** The worlds differ only in what follows acts of `D`, and there by a factor of at most `1 / ρ`. A learner that tells them apart from a life lived by `π`, with error at most `δ`, had `D` done, for every `n`, at least `n (1 - δ - δ / ρ ^ n)` times in the mean, in the world `q`. -/
theorem must_go_still (hD : ∀ t, MeasurableSet (D t)) {ρ : ℝ≥0∞} (hρ : ρ ≠ 0) (hρ1 : ρ ≤ 1) (off : ∀ t y, y ∉ D t → q t y = q₀ t y) (on : ∀ t, ∀ y ∈ D t, ρ • q t y ≤ q₀ t y) (n : ℕ) {N : ℕ} {V : Set (Θ × Past S A O N)} (hV : MeasurableSet V) {δ : ℝ≥0∞}
    (yes : 1 ≤ life μ q π N V + δ) (no : life μ q₀ π N V ≤ δ) : n * (1 - (δ + δ / ρ ^ n)) ≤ ∑ t ∈ Finset.range N, ∫⁻ x, π t x.2 {a | (x, a) ∈ D t} ∂life μ q π t := by
  have hρt : ρ ≠ ⊤ := (hρ1.trans_lt ENNReal.one_lt_top).ne
  have p0 : ρ ^ n ≠ 0 := pow_ne_zero _ hρ
  have pt : ρ ^ n ≠ ⊤ := ENNReal.pow_ne_top hρt
  have mL : MeasurableSet {x : Θ × Past S A O N | seen D N x < n} := seen_meas hD N (measurableSet_Iio (a := n))
  have h1 : ρ ^ n * life μ q π N (V ∩ {x | seen D N x < n}) ≤ δ := by
    refine le_trans ?_ ((weighed (μ := μ) (π := π) hD off on N (f := V.indicator 1) (measurable_one.indicator hV)).trans_eq (lintegral_indicator_one hV) |>.trans no)
    rw [← lintegral_indicator_one (hV.inter mL), ← lintegral_const_mul _ (measurable_one.indicator (hV.inter mL))]
    refine lintegral_mono fun x => ?_
    by_cases hx : x ∈ V ∩ {x | seen D N x < n}
    · rw [Set.indicator_of_mem hx, Set.indicator_of_mem hx.1]
      simp only [Pi.one_apply, mul_one]
      exact pow_le_pow_of_le_one zero_le hρ1 (le_of_lt hx.2)
    · rw [Set.indicator_of_notMem hx, mul_zero]; exact bot_le
  have h2 : (n : ℝ≥0∞) * life μ q π N {x | n ≤ seen D N x} ≤ ∫⁻ x, (seen D N x : ℝ≥0∞) ∂life μ q π N := by
    refine le_trans ?_ (mul_meas_ge_le_lintegral ((measurable_from_top (f := fun n : ℕ => (n : ℝ≥0∞))).comp (seen_meas hD N)) n)
    gcongr
    exact fun h => Nat.cast_le.2 h
  rw [← seen_mean hD]
  refine le_trans ?_ h2
  gcongr
  rw [tsub_le_iff_right]
  have h3 : life μ q π N (V ∩ {x | seen D N x < n}) ≤ δ / ρ ^ n := (ENNReal.le_div_iff_mul_le (Or.inl p0) (Or.inl pt)).2 (by rwa [mul_comm])
  calc 1 ≤ life μ q π N V + δ := yes
    _ ≤ (life μ q π N (V ∩ {x | seen D N x < n}) + life μ q π N {x | n ≤ seen D N x}) + δ := by
      gcongr
      refine (measure_mono fun x hx => ?_).trans (measure_union_le _ _)
      rcases lt_or_ge (seen D N x) n with h | h
      exacts [Or.inl ⟨hx, h⟩, Or.inr h]
    _ ≤ (δ / ρ ^ n + life μ q π N {x | n ≤ seen D N x}) + δ := by gcongr
    _ = _ := by ring
end Teach

theorem cap {A B : Type*} [MeasurableSpace A] [MeasurableSpace B] [Nonempty A] {k : A → B → ℝ≥0∞} (ξ : Measure B) [IsProbabilityMeasure ξ] {σ C : ℝ≥0∞} (hk : ∀ a b, σ ≤ k a b) (h : ∀ a, ∫⁻ b, k a b ∂ξ ≤ C) : σ ≤ C := by
  obtain ⟨a⟩ := ‹Nonempty A›
  calc σ = ∫⁻ _, σ ∂ξ := by simp
    _ ≤ _ := (lintegral_mono fun b => hk a b).trans (h a)

end SpillChecks
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.SpillChecks.must_go_still
#print axioms Bamdp.WholeLife.SpillChecks.cap
