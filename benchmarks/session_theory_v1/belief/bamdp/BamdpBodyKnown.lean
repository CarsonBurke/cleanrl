import BamdpFewDraws

/-!
# What can be learned from movement, when pay shows late

The setting is that of `BamdpFewDraws`: any policy, any memory. The world has two parts. `M` is how the body answers, `W` all else, and what practice comes to is in `W` as far as early movement does not tell it. Movement may be seen at every act, exactly, and may depend on all of the past. Pay says nothing of `W` until something good was practised `τ` times.

* `tested`: the chance that a life makes the world speak is the chance that its acts would have made another world speak **with the same body** and the rest drawn afresh.
* `few_draws`, `few_draws_pay`, `needed`: all bounds of `BamdpFewDraws` hold with `P (s, m)`, the chance of the best single guess **of one who is told the whole body at the start**. So movement can lift the guess up to the mean of `P (s, m)` and no further, however much of it is seen. To get the share `φ`, that mean has to be at least `2 φ τ / (N + 1)`. If neither the later pay nor what is good hangs on the body, given what is known, movement counts for nothing.
* `few_nats`: with any likeness between trials. Only the nats count that are seen beyond what the body says, and `p` is the luck of one who knows the body.
* `trust`: if from trial `k` on what is known of the body gives a good trial with chance `β`, at most `k + 1 / β` trials are lost.
* `insured`: if a share `γ` of the trials asks nothing of the movement, at most `1 / (γ β₀)` are lost in any world, right or wrong. The price if movement was right is a factor `1 / (1 - γ)` on `1 / β`, by `trust`.
* `linear_stuck`: three wants; pay falls and then rises. A tilt linear in the want leaves the gain for ever if it follows its exact mean slopes with a fixed spread; with a learned spread it doesn't (`square_free` in `review/onelife`). `BamdpDrawLaw.one_life` allows any claims, also linear ones, but its corrections are kept for each want and not put into the straight line.

What it does not say.
* What is seen of the body late, after the practice, is not in `M`, or `P` would be 1. Where the line is drawn is the modeller's choice; every choice gives a true bound.
* How well early movement tells later pay is not proved and cannot be: it is a fact about the world (`P`), or a claim.
* `linear_stuck` is about the slope itself. That a learner with small steps and noise follows it is by hand.
* Not new in kind: conditioning, geometric trials, policy gradients in a valley.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace BodyKnown
open FewDraws
universe u

section Any
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {q : World Θ S A O} [∀ t, IsMarkovKernel (q t)] {π : Policy S A O} [∀ t, IsMarkovKernel (π t)]
  {R : ∀ t, Set ((Θ × Past S A O t) × A)} {ℓ : ∀ t, ((Θ × Past S A O t) × A) × O → ℝ}

/-! ### Two worlds that are alike until one shows itself -/

/-- Until it shows itself the world is lived in like the other. -/
lemma hush {q₀ : World Θ S A O} [∀ t, IsMarkovKernel (q₀ t)] {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = q₀ t y) : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, (Loud R t)ᶜ.indicator f x ∂life μ q π t = ∫⁻ x, (Loud R t)ᶜ.indicator f x ∂life μ q₀ π t
  | 0, f, _ => rfl
  | t + 1, f, hf => by
    classical
    have hf' := hf.indicator (loud_meas hR (t + 1)).compl
    set F : Θ × Past S A O t → ℝ≥0∞ := fun x => ∫⁻ a, ∫⁻ o, (Loud R (t + 1))ᶜ.indicator f (x.1, (x.2, (a, o))) ∂q₀ t (x, a) ∂π t x.2 with hF
    have mF : Measurable F := inner_meas' t (inner_meas t hf')
    have h0 : ∀ x ∈ Loud R t, ∀ a o, (Loud R (t + 1))ᶜ.indicator f (x.1, (x.2, (a, o))) = 0 := fun x hx a o => Set.indicator_of_notMem (by simp [Loud, hx]) _
    have h1 : ∀ x, F x = (Loud R t)ᶜ.indicator F x := fun x => by
      by_cases hx : x ∈ Loud R t
      · rw [Set.indicator_of_notMem (by simpa using hx)]; simp only [hF, h0 x hx, lintegral_zero]
      · rw [Set.indicator_of_mem (by simpa using hx)]
    rw [lint_succ t hf', lint_succ t hf']
    calc _ = ∫⁻ x, (Loud R t)ᶜ.indicator F x ∂life μ q π t := lintegral_congr fun x => ?_
      _ = ∫⁻ x, (Loud R t)ᶜ.indicator F x ∂life μ q₀ π t := hush hR hq t mF
      _ = _ := lintegral_congr fun x => (h1 x).symm
    rw [← h1]
    by_cases hx : x ∈ Loud R t
    · simp only [hF, h0 x hx, lintegral_zero]
    refine lintegral_congr fun a => ?_
    by_cases ha : (x, a) ∈ R t
    · have h2 : ∀ o, (Loud R (t + 1))ᶜ.indicator f (x.1, (x.2, (a, o))) = 0 := fun o => Set.indicator_of_notMem (by simp [Loud, ha]) _
      simp only [h2, lintegral_zero]
    · rw [hq t (x, a) hx ha]

lemma loud_same {q₀ : World Θ S A O} [∀ t, IsMarkovKernel (q₀ t)] {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = q₀ t y) (t : ℕ) :
    life μ q π t (Loud R t) = life μ q₀ π t (Loud R t) := by
  have hL := loud_meas hR t
  have h1 := hush (μ := μ) (π := π) hR hq t (f := 1) measurable_one
  rw [lintegral_indicator_one hL.compl, lintegral_indicator_one hL.compl] at h1
  have p1 : IsProbabilityMeasure (life μ q π t) := life_prob t
  have p2 : IsProbabilityMeasure (life μ q₀ π t) := life_prob t
  have h2 := prob_compl_eq_one_sub (μ := life μ q π t) hL.compl
  have h3 := prob_compl_eq_one_sub (μ := life μ q₀ π t) hL.compl
  rw [compl_compl] at h2 h3
  rw [h2, h3, h1]

lemma evid_life {q₀ : World Θ S A O} [∀ t, IsMarkovKernel (q₀ t)] {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (mℓ : ∀ t, Measurable (ℓ t)) (pℓ : ∀ t y, 0 < ℓ t y) (hq : ∀ t y, q t y = (q₀ t y).withDensity fun o => ENNReal.ofReal (ℓ t (y, o))) : ∀ t,
    life μ q π t = (life μ q₀ π t).withDensity fun x => ENNReal.ofReal (evid ℓ t x)
  | 0 => by simp [life, evid]
  | t + 1 => by
    have mE := fun t => (evid_meas mℓ t).ennreal_ofReal
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have mf : Measurable fun x : Θ × Past S A O (t + 1) => ENNReal.ofReal (evid ℓ (t + 1) x) * f x := (mE (t + 1)).mul hf
    have m1 : Measurable fun x : Θ × Past S A O (t + 1) => ENNReal.ofReal (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) * f x := ((mℓ t).comp (evid_step t)).ennreal_ofReal.mul hf
    set F : Θ × Past S A O t → ℝ≥0∞ := fun x : Θ × Past S A O t => ∫⁻ a, ∫⁻ o, ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) ∂q₀ t (x, a) ∂π t x.2 with hF
    have mF : Measurable F := inner_meas' t (inner_meas (q := q₀) t m1)
    have ho : ∀ (x : Θ × Past S A O t) (a : A), Measurable fun o => f (x.1, (x.2, (a, o))) := fun x a => hf.comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
    have hl : ∀ (x : Θ × Past S A O t) (a : A), Measurable fun o => ENNReal.ofReal (ℓ t ((x, a), o)) := fun x a => ((mℓ t).comp measurable_prodMk_left).ennreal_ofReal
    rw [lintegral_withDensity_eq_lintegral_mul _ (mE (t + 1)) hf, lint_succ t hf]
    change _ = ∫⁻ x : Θ × Past S A O (t + 1), ENNReal.ofReal (evid ℓ (t + 1) x) * f x ∂life μ q₀ π (t + 1)
    rw [lint_succ t mf]
    calc _ = ∫⁻ x, F x ∂life μ q π t := lintegral_congr fun x => lintegral_congr fun a => by
          rw [hq, lintegral_withDensity_eq_lintegral_mul _ (hl x a) (ho x a)]; rfl
      _ = ∫⁻ x, ENNReal.ofReal (evid ℓ t x) * F x ∂life μ q₀ π t := by
        rw [evid_life mℓ pℓ hq t, lintegral_withDensity_eq_lintegral_mul _ (mE t) mF]; rfl
      _ = _ := lintegral_congr fun x => by
        have m2 : Measurable fun a => ∫⁻ o, ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) ∂q₀ t (x, a) := by
          have h5 := (inner_meas (q := q₀) t m1).comp (measurable_prodMk_left (x := x))
          exact h5
        change ENNReal.ofReal (evid ℓ t x) * ∫⁻ a, ∫⁻ o, ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) ∂q₀ t (x, a) ∂π t x.2 = _
        rw [← lintegral_const_mul _ m2]
        refine lintegral_congr fun a => ?_
        have m3 : Measurable fun o => ENNReal.ofReal (ℓ t ((x, a), o)) * f (x.1, (x.2, (a, o))) := (hl x a).mul (ho x a)
        rw [← lintegral_const_mul _ m3]
        refine lintegral_congr fun o => ?_
        rw [evid, ENNReal.ofReal_mul (evid_pos pℓ t _).le, mul_assoc]

/-! ### If movement counts, and if it does not -/

/-- As `FewDraws.soon`, with a chance `β t` that may grow as the body is learned. -/
theorem later {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) {β : ℕ → ℝ≥0∞} (hβ : ∀ t, ∀ x ∉ Loud R t, β t ≤ π t x.2 {a | (x, a) ∈ R t}) :
    ∀ n, life μ q π n (Loud R n)ᶜ ≤ ∏ t ∈ Finset.range n, (1 - β t)
  | 0 => by have := life_prob (μ := μ) (q := q) (π := π) 0; rw [Finset.range_zero, Finset.prod_empty]; exact prob_le_one
  | n + 1 => by
    classical
    have hL := (loud_meas hR (n + 1)).compl
    rw [← lintegral_indicator_one hL, lint_succ n (measurable_one.indicator hL)]
    calc _ ≤ ∫⁻ x, (Loud R n)ᶜ.indicator (fun _ => 1 - β n) x ∂life μ q π n := lintegral_mono fun x => ?_
      _ = (1 - β n) * life μ q π n (Loud R n)ᶜ := by rw [lintegral_indicator (loud_meas hR n).compl, setLIntegral_const]
      _ ≤ _ := by rw [Finset.prod_range_succ, mul_comm]; gcongr; exact later hR hβ n
    have hS : MeasurableSet {a | (x, a) ∈ R n} := measurable_prodMk_left (hR n)
    have h2 : ∀ a o, (Loud R (n + 1))ᶜ.indicator (1 : Θ × Past S A O (n + 1) → ℝ≥0∞) (x.1, (x.2, (a, o))) = if x ∈ Loud R n ∨ (x, a) ∈ R n then 0 else 1 := fun a o => by
      by_cases h : x ∈ Loud R n ∨ (x, a) ∈ R n
      · rw [Set.indicator_of_notMem (Set.notMem_compl_iff.2 h), ite_eq_left h]
      · rw [Set.indicator_of_mem (show _ ∈ (Loud R (n + 1))ᶜ from h), ite_eq_right h]; rfl
    simp only [h2, lintegral_const, measure_univ, mul_one]
    by_cases hx : x ∈ Loud R n
    · simp [hx]
    · rw [Set.indicator_of_mem (show x ∈ (Loud R n)ᶜ from hx)]
      have h3 : ∀ a, (if x ∈ Loud R n ∨ (x, a) ∈ R n then (0 : ℝ≥0∞) else 1) = {a | (x, a) ∈ R n}ᶜ.indicator 1 a := fun a => by
        by_cases h : (x, a) ∈ R n <;> simp [hx, h]
      simp only [h3]
      rw [lintegral_indicator_one hS.compl, prob_compl_eq_one_sub hS]
      exact tsub_le_tsub_left (hβ n x hx) 1

/-- **Trust, and a share kept back.** An act is a whole trial. If from the `k`-th trial on what is remembered of the body makes a trial good with a chance of at least `β`, at most `k + 1 / β` trials are lost in the mean. -/
theorem trust {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) {k : ℕ} {β : ℝ≥0∞} (hβ1 : β ≤ 1) (hβ : ∀ t ≥ k, ∀ x ∉ Loud R t, β ≤ π t x.2 {a | (x, a) ∈ R t}) (N : ℕ) :
    ∑ n ∈ Finset.range N, life μ q π n (Loud R n)ᶜ ≤ k + β⁻¹ := by
  have h1 := later (μ := μ) (q := q) (π := π) hR (β := fun t => if k ≤ t then β else 0) fun t x hx => by
    beta_reduce; split_ifs with h
    · exact hβ t h x hx
    · exact bot_le
  have p : ∀ n, life μ q π n (Loud R n)ᶜ ≤ 1 := fun n => by have := life_prob (μ := μ) (q := q) (π := π) n; exact prob_le_one
  have h2 : ∀ n, ∏ t ∈ Finset.range (k + n), (1 - (if k ≤ t then β else 0)) = (1 - β) ^ n := fun n => by
    rw [Finset.prod_range_add, Finset.prod_eq_one fun t ht => by rw [ite_eq_right (by simpa using ht), tsub_zero], one_mul]
    simp
  calc _ ≤ ∑ n ∈ Finset.range (k + N), life μ q π n (Loud R n)ᶜ := Finset.sum_le_sum_of_subset (Finset.range_subset_range.2 (Nat.le_add_left _ _))
    _ = ∑ n ∈ Finset.range k, life μ q π n (Loud R n)ᶜ + ∑ n ∈ Finset.range N, life μ q π (k + n) (Loud R (k + n))ᶜ := Finset.sum_range_add _ _ _
    _ ≤ ∑ _n ∈ Finset.range k, 1 + ∑ n ∈ Finset.range N, (1 - β) ^ n := add_le_add (Finset.sum_le_sum fun n _ => p n) (Finset.sum_le_sum fun n _ => (h1 (k + n)).trans_eq (h2 n))
    _ ≤ k + β⁻¹ := by
      gcongr
      · simp
      · exact (sum_le_tsum _).trans_eq (by rw [ENNReal.tsum_geometric, ENNReal.sub_sub_cancel ENNReal.one_ne_top hβ1])

/-- **The insurance.** A share `γ` of the trials is from a law `ν` that asks nothing of the movement. Then whatever the movement made the learner believe, and in any world, at most `1 / (γ β₀)` trials are lost, `β₀` the chance of a good trial under `ν`. -/
theorem insured {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (hR : ∀ t, MeasurableSet (R t)) {ν : Measure A} [IsProbabilityMeasure ν] {γ β₀ : ℝ≥0∞} (hγ1 : γ ≤ 1) (hγ : ∀ t p, γ • ν ≤ π t p) (h0 : ∀ t, ∀ x ∉ Loud R t, β₀ ≤ ν {a | (x, a) ∈ R t}) (N : ℕ) :
    ∑ n ∈ Finset.range N, life μ q π n (Loud R n)ᶜ ≤ (γ * β₀)⁻¹ := by
  obtain ⟨x⟩ : Nonempty (Θ × Past S A O 0) := nonempty_of_isProbabilityMeasure μ
  have hb : β₀ ≤ 1 := (h0 0 x (Set.notMem_empty x)).trans prob_le_one
  simpa using trust (μ := μ) (q := q) (π := π) hR (k := 0) (β := γ * β₀) (mul_le_one hγ1 hb) (fun t _ x hx => (by gcongr; exact h0 t x hx : γ * β₀ ≤ γ * ν {a | (x, a) ∈ R t}).trans (hγ t x.2 _)) N

end Any

/-! ### The body and the pay -/

variable {M W S A O : Type u} [mM : MeasurableSpace M] [mW : MeasurableSpace W] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {ρ : Measure (S × M)} [IsProbabilityMeasure ρ] {κ : Kernel (S × M) W} [IsMarkovKernel κ] {q : World (M × W) S A O} [∀ t, IsMarkovKernel (q t)]
  {r : World M S A O} [∀ t, IsMarkovKernel (r t)] {π : Policy S A O} [∀ t, IsMarkovKernel (π t)]

/-- The start of a life. `M` is how the body answers, `W` all else. `κ (s, m)` is what is known of the rest by one who remembers `s` **and is told all of `m`**. -/
noncomputable def born (ρ : Measure (S × M)) (κ : Kernel (S × M) W) : Measure ((M × W) × S) := (ρ ⊗ₘ κ).map fun y => ((y.1.2, y.2), y.1.1)

instance born_prob : IsProbabilityMeasure (born ρ κ) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

/-- A world that shows how the body moves, in any way and as often as it likes, and nothing of the rest. -/
noncomputable def bare (r : World M S A O) : World (M × W) S A O := fun t => (r t).comap (fun y => ((y.1.1.1, y.1.2), y.2)) (by fun_prop)

instance bare_markov (t : ℕ) : IsMarkovKernel (bare (W := W) r t) := by unfold bare; infer_instance

lemma lint_born {f : (M × W) × S → ℝ≥0∞} (hf : Measurable f) : ∫⁻ x, f x ∂born ρ κ = ∫⁻ y, ∫⁻ w, f ((y.2, w), y.1) ∂κ y ∂ρ := by
  have hp : Measurable fun y : (S × M) × W => ((y.1.2, y.2), y.1.1) := by fun_prop
  have h : Measurable fun y : (S × M) × W => f ((y.1.2, y.2), y.1.1) := hf.comp hp
  rw [born, lintegral_map hf hp, Measure.lintegral_compProd h]

/-- However the body moved, the rest stays as it was for one who knew the body from the start. -/
lemma as_before : ∀ t {f : (M × W) × Past S A O t → ℝ≥0∞}, Measurable f →
    ∫⁻ x, f x ∂life (born ρ κ) (bare r) π t = ∫⁻ x, ∫⁻ w, f ((x.1.1, w), x.2) ∂κ (root t x.2, x.1.1) ∂life (born ρ κ) (bare r) π t
  | 0, f, hf => by
    have h1 : Measurable fun x : (M × W) × S => ∫⁻ w, f ((x.1.1, w), x.2) ∂κ (x.2, x.1.1) := by
      have h2 : Measurable fun y : (S × M) × W => f ((y.1.2, y.2), y.1.1) := hf.comp (by fun_prop)
      have h3 : Measurable fun y : S × M => ∫⁻ w, f ((y.2, w), y.1) ∂κ y := h2.lintegral_kernel_prod_right'
      exact h3.comp (by fun_prop : Measurable fun x : (M × W) × S => (x.2, x.1.1))
    change ∫⁻ x, f x ∂born ρ κ = ∫⁻ x : (M × W) × S, ∫⁻ w, f ((x.1.1, w), x.2) ∂κ (x.2, x.1.1) ∂born ρ κ
    rw [lint_born hf, lint_born h1]
    exact lintegral_congr fun s => by simp
  | t + 1, f, hf => by
    set Φ : (M × W) × Past S A O t → ℝ≥0∞ := fun x => ∫⁻ a, ∫⁻ o, f (x.1, (x.2, (a, o))) ∂bare r t (x, a) ∂π t x.2 with hΦ
    have mΦ : Measurable Φ := inner_meas' t (inner_meas t hf)
    have h1 : Measurable fun x : (M × W) × Past S A O (t + 1) => ∫⁻ w, f ((x.1.1, w), x.2) ∂κ (root (t + 1) x.2, x.1.1) := by
      have mr : Measurable fun y : M × Past S A O (t + 1) => (root (t + 1) y.2, y.1) := ((root_meas (t + 1)).comp measurable_snd).prodMk measurable_fst
      have h2 : Measurable fun y : (M × Past S A O (t + 1)) × W => f ((y.1.1, y.2), y.1.2) := hf.comp (by fun_prop)
      have := h2.lintegral_kernel_prod_right' (κ := κ.comap _ mr)
      simp only [Kernel.comap_apply] at this
      exact this.comp (by fun_prop : Measurable fun x : (M × W) × Past S A O (t + 1) => (x.1.1, x.2))
    rw [lint_succ t hf, lint_succ t h1]
    refine (as_before t mΦ).trans (lintegral_congr fun x => ?_)
    have m1 : Measurable fun y : (W × A) × O => f ((x.1.1, y.1.1), (x.2, (y.1.2, y.2))) := hf.comp (Measurable.prodMk (by fun_prop) (Measurable.prodMk measurable_const (by fun_prop)))
    have m2 : Measurable fun y : W × A => ∫⁻ o, f ((x.1.1, y.1), (x.2, (y.2, o))) ∂r t ((x.1.1, x.2), y.2) := by
      have := m1.lintegral_kernel_prod_right' (κ := (r t).comap (fun y : W × A => ((x.1.1, x.2), y.2)) (by fun_prop))
      simpa only [Kernel.comap_apply] using this
    change ∫⁻ w, ∫⁻ a, ∫⁻ o, f ((x.1.1, w), (x.2, (a, o))) ∂r t ((x.1.1, x.2), a) ∂π t x.2 ∂κ (root t x.2, x.1.1) = ∫⁻ a, ∫⁻ o, ∫⁻ w, f ((x.1.1, w), (x.2, (a, o))) ∂κ (root t x.2, x.1.1) ∂r t ((x.1.1, x.2), a) ∂π t x.2
    rw [lintegral_lintegral_swap m2.aemeasurable]
    refine lintegral_congr fun a => ?_
    have m3 : Measurable fun y : W × O => f ((x.1.1, y.1), (x.2, (a, y.2))) := hf.comp (Measurable.prodMk (by fun_prop) (Measurable.prodMk measurable_const (by fun_prop)))
    exact lintegral_lintegral_swap m3.aemeasurable

lemma root_law : ∀ t {f : S × M → ℝ≥0∞}, Measurable f → ∫⁻ x, f (root t x.2, x.1.1) ∂life (born ρ κ) q π t = ∫⁻ y, f y ∂ρ
  | 0, f, hf => by
    change ∫⁻ x : (M × W) × S, f (x.2, x.1.1) ∂born ρ κ = _
    have h : Measurable fun x : (M × W) × S => f (x.2, x.1.1) := hf.comp (by fun_prop)
    rw [lint_born h]; simp
  | t + 1, f, hf => by
    have h : Measurable fun x : (M × W) × Past S A O (t + 1) => f (root (t + 1) x.2, x.1.1) := hf.comp (((root_meas (t + 1)).comp measurable_snd).prodMk (by fun_prop))
    rw [lint_succ t h, ← root_law t hf]
    simp [root]

/-! ### What movement can count for -/

variable {R : ∀ t, Set (((M × W) × Past S A O t) × A)} {Z : Type*} (kind : ∀ t, Past S A O t × A → Z)

/-- **What a life tests.** Any policy, with any memory. The chance that the world has shown itself within `t` acts is the chance that the acts of a life that shows movement alone would have made another world speak: one with the same body, the rest drawn afresh from what is known at the start and of the body. -/
theorem tested (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = bare r t y) (t : ℕ) :
    life (born ρ κ) q π t (Loud R t) = ∫⁻ x, κ (root t x.2, x.1.1) {w | ((x.1.1, w), x.2) ∈ Loud R t} ∂life (born ρ κ) (bare r) π t := by
  have hL := loud_meas hR t
  rw [loud_same hR hq, ← lintegral_indicator_one hL, as_before t (measurable_one.indicator hL)]
  refine lintegral_congr fun x => ?_
  have h3 : MeasurableSet {w | ((x.1.1, w), x.2) ∈ Loud R t} := hL.preimage (by fun_prop : Measurable fun w : W => ((x.1.1, w), x.2))
  rw [← lintegral_indicator_one h3]; rfl

open Classical in
/-- **A life holds few trials.** Any policy, with any memory; no draw is kept, or many are. `kind` names what an act practises, read from the past and the act, in any set `Z`. The world shows how the body moves, and nothing else until something that is good in it has been practised `τ` times, in one piece or not. `P (s, m)` bounds the chance of any single thing to be good, given all that is known at the start **and the whole body `m`**.
Then the chance that the world has shown itself within `t` acts is at most `t / τ` times the mean of `P`. -/
theorem few_draws (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = bare r t y) {Good : M × W → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S × M → ℝ≥0∞} (mP : Measurable P) (hP : ∀ y z, κ y {w | Good (y.2, w) z} ≤ P y) (t : ℕ) :
    life (born ρ κ) q π t (Loud R t) ≤ (t / τ : ℕ) * ∫⁻ y, P y ∂ρ := by
  have h1 : ∀ t (x : (M × W) × Past S A O t), x ∈ Loud R t → ∃ z, Good x.1 z ∧ τ ≤ (seq kind t x.2).count z := fun t => by
    induction t with
    | zero => intro x hx; exact absurd hx (Set.notMem_empty _)
    | succ t ih =>
      rintro x (hx | hx)
      · obtain ⟨z, h2, h3⟩ := ih _ hx
        exact ⟨z, h2, h3.trans (List.count_le_count_cons ..)⟩
      · obtain ⟨h2, h3⟩ := hs t _ hx
        exact ⟨_, h2, by rw [seq, List.count_cons_self]; exact h3⟩
  have h2 : ∀ (b : M) (h : Past S A O t), κ (root t h, b) {w | ((b, w), h) ∈ Loud R t} ≤ (t / τ : ℕ) * P (root t h, b) := fun b h => by
    set J := (seq kind t h).toFinset.filter fun z => τ ≤ (seq kind t h).count z with hJ
    have h3 : J.card * τ ≤ t := by
      calc J.card * τ = ∑ _z ∈ J, τ := by simp
        _ ≤ ∑ z ∈ J, (seq kind t h).count z := Finset.sum_le_sum fun z hz => (Finset.mem_filter.1 hz).2
        _ ≤ ∑ z ∈ (seq kind t h).toFinset, (seq kind t h).count z := Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
        _ = t := by rw [List.sum_toFinset_count_eq_length, seq_len]
    calc _ ≤ κ (root t h, b) (⋃ z ∈ J, {w | Good (b, w) z}) := measure_mono fun w hθ => by
          obtain ⟨z, h4, h5⟩ := h1 t _ hθ
          exact Set.mem_biUnion (Finset.mem_coe.2 (Finset.mem_filter.2 ⟨List.mem_toFinset.2 (List.count_pos_iff.1 (hτ.trans_le h5)), h5⟩)) h4
      _ ≤ ∑ z ∈ J, κ (root t h, b) {w | Good (b, w) z} := measure_biUnion_finset_le _ _
      _ ≤ ∑ _z ∈ J, P (root t h, b) := Finset.sum_le_sum fun z _ => hP (root t h, b) z
      _ = J.card * P (root t h, b) := by simp
      _ ≤ _ := by gcongr; exact (Nat.le_div_iff_mul_le hτ).2 h3
  have hL := loud_meas hR t
  have mPr : Measurable fun x : (M × W) × Past S A O t => P (root t x.2, x.1.1) := mP.comp (((root_meas t).comp measurable_snd).prodMk (by fun_prop))
  rw [loud_same hR hq, ← lintegral_indicator_one hL, as_before t (measurable_one.indicator hL), ← root_law (κ := κ) (q := bare r) (π := π) t mP, ← lintegral_const_mul _ mPr]
  refine lintegral_mono fun x => ?_
  have h3 : MeasurableSet {w | ((x.1.1, w), x.2) ∈ Loud R t} := hL.preimage (by fun_prop : Measurable fun w : W => ((x.1.1, w), x.2))
  calc _ = ∫⁻ w, {w | ((x.1.1, w), x.2) ∈ Loud R t}.indicator 1 w ∂κ (root t x.2, x.1.1) := rfl
    _ ≤ _ := by rw [lintegral_indicator_one h3]; exact h2 x.1.1 x.2

open Classical in
/-- **What it means for pay.** Pay is at most `u` per act until the world has shown itself, and at most `u + G` after. Of the `N G` that could be gained, any policy gets in the mean at most the share `N P / (2 τ)`, about: half of the number of trials that the life holds, times the chance of the best single guess of one who knows the body. -/
theorem few_draws_pay (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = bare r t y) {Good : M × W → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S × M → ℝ≥0∞} (mP : Measurable P) (hP : ∀ y z, κ y {w | Good (y.2, w) z} ≤ P y)
    {g : ∀ t, (M × W) × Past S A O (t + 1) → ℝ≥0∞} {u G : ℝ≥0∞} (h0 : ∀ t x, x ∉ Loud R (t + 1) → g t x ≤ u) (h1 : ∀ t x, g t x ≤ u + G) (N : ℕ) :
    ∑ t ∈ Finset.range N, ∫⁻ x, g t x ∂life (born ρ κ) q π (t + 1) ≤ N * u + G * ((∫⁻ y, P y ∂ρ) * ∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ)) := by
  have h2 : ∀ t, ∫⁻ x, g t x ∂life (born ρ κ) q π (t + 1) ≤ u + G * (((t + 1) / τ : ℕ) * ∫⁻ y, P y ∂ρ) := fun t => by
    have hL := loud_meas hR (t + 1)
    have p1 : IsProbabilityMeasure (life (born ρ κ) q π (t + 1)) := life_prob (t + 1)
    calc _ ≤ ∫⁻ x, (u + G * (Loud R (t + 1)).indicator 1 x) ∂life (born ρ κ) q π (t + 1) := lintegral_mono fun x => by
          by_cases hx : x ∈ Loud R (t + 1)
          · simpa [hx] using h1 t x
          · simpa [hx] using h0 t x hx
      _ = u + G * life (born ρ κ) q π (t + 1) (Loud R (t + 1)) := by
        rw [lintegral_add_left measurable_const, lintegral_const_mul _ (measurable_one.indicator hL), lintegral_indicator_one hL]; simp
      _ ≤ _ := by gcongr; exact few_draws kind hR hq hτ hs mP hP (t + 1)
  refine (Finset.sum_le_sum fun t _ => h2 t).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  simp [mul_comm]

open Classical in
/-- **What movement must tell.** To get the share `φ` of all that could be gained, by any policy with any memory, the best single guess of one who knows the whole body must be good, in the mean over bodies, with a chance of at least `2 φ τ / (N + 1)`: `2 φ` over the number of trials that the life holds. -/
theorem needed (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = bare r t y) {Good : M × W → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S × M → ℝ≥0∞} (mP : Measurable P) (hP : ∀ y z, κ y {w | Good (y.2, w) z} ≤ P y)
    {g : ∀ t, (M × W) × Past S A O (t + 1) → ℝ≥0∞} {u G φ : ℝ≥0∞} (hu : u ≠ ⊤) (hG : G ≠ 0) (hG' : G ≠ ⊤) (h0 : ∀ t x, x ∉ Loud R (t + 1) → g t x ≤ u) (h1 : ∀ t x, g t x ≤ u + G) {N : ℕ} (hN : 0 < N)
    (hφ : N * u + φ * (N * G) ≤ ∑ t ∈ Finset.range N, ∫⁻ x, g t x ∂life (born ρ κ) q π (t + 1)) : 2 * φ * τ ≤ (N + 1) * ∫⁻ y, P y ∂ρ := by
  have h2 := hφ.trans (few_draws_pay kind hR hq hτ hs mP hP h0 h1 N)
  have h3 : φ * (N * G) ≤ G * ((∫⁻ y, P y ∂ρ) * ∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ)) := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top N) hu)).1 h2
  have h4 : φ * N ≤ (∫⁻ y, P y ∂ρ) * ∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ) := by
    rw [← ENNReal.mul_le_mul_iff_right hG hG']; convert h3 using 1; ring
  have h5 : (∑ t ∈ Finset.range N, (t + 1) / τ) * τ * 2 ≤ N * (N + 1) := by
    have h7 : N * (N + 1) = (∑ i ∈ Finset.range (N + 1), i) * 2 := by rw [Finset.sum_range_id_mul_two, Nat.add_sub_cancel, mul_comm]
    rw [Finset.sum_mul, h7, Finset.sum_range_succ' _ N]
    exact Nat.mul_le_mul_right 2 ((Finset.sum_le_sum fun t _ => Nat.div_mul_le_self _ _).trans (by simp))
  have h6 : (∑ t ∈ Finset.range N, (((t + 1) / τ : ℕ) : ℝ≥0∞)) * τ * 2 ≤ N * (N + 1) := by exact_mod_cast h5
  have hN0 : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast hN.ne'
  rw [← ENNReal.mul_le_mul_iff_right hN0 (ENNReal.natCast_ne_top N)]
  calc _ = φ * N * (τ * 2) := by ring
    _ ≤ (∫⁻ y, P y ∂ρ) * (∑ t ∈ Finset.range N, ((t + 1) / τ : ℕ)) * (τ * 2) := by gcongr
    _ = (∫⁻ y, P y ∂ρ) * ((∑ t ∈ Finset.range N, (((t + 1) / τ : ℕ) : ℝ≥0∞)) * τ * 2) := by push_cast; ring
    _ ≤ (∫⁻ y, P y ∂ρ) * (N * (N + 1)) := by gcongr
    _ = _ := by ring

variable {ℓ : ∀ t, (((M × W) × Past S A O t) × A) × O → ℝ}

/-- **A life holds few nats.** Any policy, and any likeness between draws: one draw may tell of all others. `ℓ` is how much likelier what is seen is in the world than in one that shows the same movement and nothing else, and `c t` bounds the mean of its logarithm, act by act: the nats that an act shows beyond movement.
`E` is any goal, a law of the draw that is good in this world, say, and `p` is the chance to be there by luck, given all that is known at the start and the whole body. Then the chance to be there after `n` acts is at most `(∑ c t + 1) / log (1 / p)`. -/
theorem few_nats (mℓ : ∀ t, Measurable (ℓ t)) (pℓ : ∀ t y, 0 < ℓ t y) (hq : ∀ t y, q t y = (bare r t y).withDensity fun o => ENNReal.ofReal (ℓ t (y, o))) {n : ℕ} {c : ℕ → ℝ}
    (hi : ∀ t < n, Integrable (fun x : (M × W) × Past S A O (t + 1) => Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2))) (life (born ρ κ) q π (t + 1)))
    (hc : ∀ t < n, ∫ x, Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) ∂life (born ρ κ) q π (t + 1) ≤ c t)
    {E : Set ((M × W) × Past S A O n)} (mE : MeasurableSet E) {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hp : ∀ b h, κ (root n h, b) {w | ((b, w), h) ∈ E} ≤ ENNReal.ofReal p) :
    (life (born ρ κ) q π n).real E ≤ (∑ t ∈ Finset.range n, c t + 1) / Real.log (1 / p) := by
  classical
  set Q := life (born ρ κ) q π n with hQ
  set P0 := life (born ρ κ) (bare r) π n with hP0
  have pQ : IsProbabilityMeasure Q := life_prob n
  have pP : IsProbabilityMeasure P0 := life_prob n
  -- the nats of a life are the nats of its acts
  have hlog : ∀ t ≤ n, Integrable (fun x => Real.log (evid ℓ t x)) (life (born ρ κ) q π t) ∧ ∫ x, Real.log (evid ℓ t x) ∂life (born ρ κ) q π t ≤ ∑ s ∈ Finset.range t, c s := fun t => by
    induction t with
    | zero => intro _; simp [evid]
    | succ t ih =>
      intro ht
      obtain ⟨i1, h1⟩ := ih (by omega)
      have hp : Measurable fun x : (M × W) × Past S A O (t + 1) => (x.1, x.2.1) := by fun_prop
      have ml : Measurable fun x => Real.log (evid ℓ t x) := (evid_meas mℓ t).log
      rw [← life_past t] at i1 h1
      have i2 : Integrable (fun x : (M × W) × Past S A O (t + 1) => Real.log (evid ℓ t (x.1, x.2.1))) (life (born ρ κ) q π (t + 1)) := (integrable_map_measure ml.aestronglyMeasurable hp.aemeasurable).1 i1
      rw [integral_map hp.aemeasurable ml.aestronglyMeasurable] at h1
      have e1 : (fun x : (M × W) × Past S A O (t + 1) => Real.log (evid ℓ (t + 1) x)) = fun x => Real.log (evid ℓ t (x.1, x.2.1)) + Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) := by
        funext x; rw [evid, Real.log_mul (evid_pos pℓ t _).ne' (pℓ t _).ne']
      rw [e1, Finset.sum_range_succ]
      exact ⟨i2.add (hi t ht), by rw [integral_add i2 (hi t ht)]; exact add_le_add h1 (hc t ht)⟩
  obtain ⟨iL, hL⟩ := hlog n le_rfl
  set lam := Real.log (1 / p) with hlam
  have hlam0 : 0 < lam := Real.log_pos (by rw [lt_div_iff₀ hp0]; linarith)
  set w : (M × W) × Past S A O n → ℝ := fun x => 1 + (1 / p - 1) * E.indicator 1 x with hw
  have mI : Measurable (E.indicator (1 : (M × W) × Past S A O n → ℝ)) := measurable_one.indicator mE
  have mw : Measurable w := (mI.const_mul _).const_add 1
  have hP0E : P0.real E ≤ p := by
    refine ENNReal.toReal_le_of_le_ofReal hp0.le ?_
    rw [← lintegral_indicator_one mE, hP0, as_before n (measurable_one.indicator mE)]
    refine (lintegral_mono fun x => ?_).trans_eq (by rw [lintegral_const, measure_univ, mul_one])
    have h3 : MeasurableSet {w | ((x.1.1, w), x.2) ∈ E} := mE.preimage (by fun_prop : Measurable fun w : W => ((x.1.1, w), x.2))
    calc _ = ∫⁻ w, {w | ((x.1.1, w), x.2) ∈ E}.indicator 1 w ∂κ (root n x.2, x.1.1) := rfl
      _ ≤ _ := by rw [lintegral_indicator_one h3]; exact hp x.1.1 x.2
  have iI : ∀ (m : Measure ((M × W) × Past S A O n)) [IsProbabilityMeasure m], Integrable (E.indicator (1 : (M × W) × Past S A O n → ℝ)) m := fun m _ => (integrable_const (1 : ℝ)).indicator mE
  have mE' := (evid_meas mℓ n).ennreal_ofReal
  have hfin : ∀ᵐ x ∂P0, ENNReal.ofReal (evid ℓ n x) < ⊤ := Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  have e2 : (fun x => (ENNReal.ofReal (evid ℓ n x)).toReal • (w x / evid ℓ n x)) = w := by
    funext x; rw [ENNReal.toReal_ofReal (evid_pos pℓ n x).le, smul_eq_mul, mul_div_cancel₀ _ (evid_pos pℓ n x).ne']
  have iw : Integrable w P0 := (integrable_const 1).add ((iI P0).const_mul _)
  have hQP : Q = P0.withDensity fun x => ENNReal.ofReal (evid ℓ n x) := evid_life mℓ pℓ hq n
  have i3 : Integrable (fun x => w x / evid ℓ n x) Q := by
    rw [hQP, integrable_withDensity_iff_integrable_smul' mE' hfin, e2]; exact iw
  have h3 : ∫ x, w x / evid ℓ n x ∂Q ≤ 2 := by
    rw [hQP, integral_withDensity_eq_integral_toReal_smul mE' hfin, e2, hw, integral_add (integrable_const _) ((iI P0).const_mul _), integral_const_mul, integral_indicator_one mE]
    have h4 : (1 / p - 1) * P0.real E ≤ (1 / p - 1) * p := mul_le_mul_of_nonneg_left hP0E (by rw [sub_nonneg, le_div_iff₀ hp0]; linarith)
    have h5 : (1 / p - 1) * p = 1 - p := by field_simp
    simp only [integral_const, probReal_univ, smul_eq_mul, mul_one]
    linarith
  have h6 : ∀ x, lam * E.indicator 1 x ≤ Real.log (evid ℓ n x) + (w x / evid ℓ n x - 1) := fun x => by
    have he := evid_pos pℓ n x
    have hw0 : 0 < w x := by
      have : 0 ≤ (1 / p - 1) * E.indicator 1 x := mul_nonneg (by rw [sub_nonneg, le_div_iff₀ hp0]; linarith) (Set.indicator_nonneg (fun _ _ => zero_le_one) _)
      rw [hw]; beta_reduce; linarith
    have h7 := Real.log_le_sub_one_of_pos (div_pos hw0 he)
    rw [Real.log_div hw0.ne' he.ne'] at h7
    have h8 : lam * E.indicator 1 x = Real.log (w x) := by
      by_cases hx : x ∈ E <;> simp [hw, hx, hlam]
    linarith
  have h9 := integral_mono ((iI Q).const_mul lam) (iL.add (i3.sub (integrable_const 1))) h6
  rw [integral_const_mul, integral_indicator_one mE] at h9
  have h10 : ∫ x, (Real.log (evid ℓ n x) + (w x / evid ℓ n x - 1)) ∂Q = ∫ x, Real.log (evid ℓ n x) ∂Q + (∫ x, w x / evid ℓ n x ∂Q - 1) := by
    rw [integral_add iL (g := fun x => w x / evid ℓ n x - 1) (i3.sub (integrable_const 1)), integral_sub i3 (integrable_const 1)]; simp only [integral_const, probReal_univ, smul_eq_mul, mul_one]; rfl
  have h11 : lam * Q.real E ≤ ∫ x, (Real.log (evid ℓ n x) + (w x / evid ℓ n x - 1)) ∂Q := h9
  rw [le_div_iff₀ hlam0, mul_comm]
  linarith


/-! ### A claim of the wrong shape -/

/-- Wants `-1`, `1`, `2` with the weights 4, 4, 1, tilted by `θ` times the want; `x = exp θ`. All three weights are times `x`. -/
noncomputable def tilted (x : ℝ) (f : ℝ → ℝ) : ℝ := (4 * f (-1) + 4 * x ^ 2 * f 1 + x ^ 3 * f 2) / (4 + 4 * x ^ 2 + x ^ 3)

/-- What a want pays: nothing at `-1`, a loss half way, and then a gain: `valley 2 = 1`. -/
noncomputable def valley (z : ℝ) : ℝ := if z = 1 then -1 else if z = 2 then 1 else 0

/-- **A tilt that is linear in the want walks away from the gain.** At every tilt `θ ≤ 0` the slope of pay, `cov (want, pay)`, is negative and pay is at most 0. So a learner whose total is linear in the want, and follows the slope from `θ = 0` with steps of any size, never earns anything, where one want pays 1 at each trial and had the chance 1/9 at the start. That slope is also what an unbiased correction by the surprises gives, and what a straight line fitted to its own trials gives, however many (at one tilt; over several, by hand). -/
theorem linear_stuck {x : ℝ} (h0 : 0 < x) (h1 : x ≤ 1) : tilted x (fun z => z * valley z) - tilted x (fun z => z) * tilted x valley < 0 ∧ tilted x valley ≤ 0 ∧ tilted x (fun _ => 1) = 1 := by
  have hZ : 0 < 4 + 4 * x ^ 2 + x ^ 3 := by positivity
  have h2 : x ^ 2 ≤ 1 := pow_le_one₀ h0.le h1
  have h3 : x ^ 3 ≤ x ^ 2 := by nlinarith [sq_nonneg x]
  have v1 : valley (-1) = 0 := by norm_num [valley]
  have v2 : valley 1 = -1 := by norm_num [valley]
  have v3 : valley 2 = 1 := by norm_num [valley]
  refine ⟨?_, ?_, ?_⟩
  · have : tilted x (fun z => z * valley z) - tilted x (fun z => z) * tilted x valley = -(4 * x ^ 2 * (8 - 3 * x - 2 * x ^ 3)) / (4 + 4 * x ^ 2 + x ^ 3) ^ 2 := by
      simp only [tilted, v1, v2, v3]; field_simp; ring
    rw [this]
    refine div_neg_of_neg_of_pos (neg_lt_zero.2 (mul_pos (by positivity) ?_)) (by positivity)
    nlinarith
  · rw [tilted, v1, v2, v3]; exact div_nonpos_of_nonpos_of_nonneg (by nlinarith) hZ.le
  · rw [tilted]; field_simp
end BodyKnown
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.BodyKnown.hush
#print axioms Bamdp.WholeLife.BodyKnown.tested
#print axioms Bamdp.WholeLife.BodyKnown.few_draws
#print axioms Bamdp.WholeLife.BodyKnown.few_draws_pay
#print axioms Bamdp.WholeLife.BodyKnown.needed
#print axioms Bamdp.WholeLife.BodyKnown.few_nats
#print axioms Bamdp.WholeLife.BodyKnown.later
#print axioms Bamdp.WholeLife.BodyKnown.trust
#print axioms Bamdp.WholeLife.BodyKnown.insured
#print axioms Bamdp.WholeLife.BodyKnown.linear_stuck
