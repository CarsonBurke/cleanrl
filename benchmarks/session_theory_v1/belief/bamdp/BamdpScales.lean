import BamdpBodyKnown
import BamdpSmallSteps

/-!
# What small learnings say of large ones

The setting is that of `BamdpSmallSteps`; an act is here one practice of a small scale. What follows a practice is counted in units of its own scale, and `w k` is its mean at scale `k`.

* `shared`: let the laws of neighbouring scales differ by at most `δ`, and let the life hold `m` practices of the large scale, so `m b ^ j` of the one `j` below it. The claim about the large one that is made of the small ones has squared error at most `s² / (m b ^ j) + (j δ)²`, with `s` the spread of one practice. What the learner does and sees may hang on all of its past; only the mean of each practice, given the past, has to be that of its scale.
  So the effective number is the largest of `1 / (1 / (m b ^ j) + (j δ / s)²)` over `j`. One scale below helps only if `(δ / s)² < (1 - 1 / b) / m`: with 50 large practices and doublings, if neighbours differ by less than a tenth of the noise of one practice.
* `good_guess`: if the claim is off by `ε` in the root mean square, and the learner takes only what is claimed at least `b`, by a law at most `D` times the law of all it could take, then what it takes is worth less than `b - g` with a chance of at most `D ε² / g²`. This is what `P` in `BamdpBodyKnown.needed` can be after the small scales were lived.
* `ladder`: what small trials leak about the next larger one, taken as it is. If from what pays at one scale a trial finds what pays at the next with a chance of at least `p k`, given all that was before, the cost up to the largest scale is at most the sum of (cost of a trial / `p k`). To guess at the largest scale at once has the chance `∏ p k`. `doubling`: if costs double and `p` is the same, all steps together cost at most `2 / p` trials of the largest scale. No law has to be the same at two scales, and the learner need not know `p`.
* `no_trace`: two worlds that are alike until the large practice is carried past its wait. A learner that gives up before, because all small ones say so, has the same law of lives in both. Nothing it lives through can tell it.

`BamdpBodyKnown.needed` gives the other side with no new proof: read `M` as all that small scales show. Then no sharing whatever can do better than the best guess of one who is told all small scales for free.

What it does not say.
* `δ` between the largest scales that were lived is measured. That the next step is no larger is assumed, and `no_trace` says it cannot be seen without going there.
* `ladder` counts trials that reach the next scale. Where a large thing shows nothing at the scale below with chance `b`, that share of worlds is lost at that step. Reaching a scale has to be seen by the learner if its acts are to hang on it; `climb` says that they do.
* If the practice that is needed, in units of the scale, changes by at most a factor `r` from one scale to the next, then `j` scales up it is known up to `r ^ j` both ways, and the reader's `wait_range` gives at most `(1 + 2 j log r) τ / p` acts lost (by hand).
* `w k` is one number. For a claim linear in `d` things `s²` becomes `d s²`, for a fixed design (by hand), and for one chosen by the learner itself with a logarithm more (self-normalised bounds, by name).
* `fair` asks for the mean given the past. If a learner starts practices when it feels lucky, this is still met. If it counts only those that it saw through, it is not.
* Not new: bias and variance of pooling, Markov's inequality, tracking of a slow drift (Kalman).
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Scales
open FewDraws BodyKnown
universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)]

/-! ### What sharing buys -/

section Share
variable {Y : ∀ t, Past S A O (t + 1) → ℝ} {u K s : ℝ}

/-- The sum of what was seen so far. -/
def total (Y : ∀ t, Past S A O (t + 1) → ℝ) : ∀ t, Past S A O t → ℝ
  | 0, _ => 0
  | t + 1, h => total Y t h.1 + Y t h

lemma total_ok (mY : ∀ t, Measurable (Y t)) (bY : ∀ t h, |Y t h| ≤ K) : ∀ t, Measurable (total Y t) ∧ ∀ h, |total Y t h| ≤ t * K
  | 0 => ⟨measurable_const, fun h => by simp [total]⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := total_ok mY bY t
    exact ⟨(h1.comp (past_meas t)).add (mY t), fun h => (abs_add_le _ _).trans (by push_cast; linarith [h2 h.1, bY t h])⟩

/-- The error of a sum of what one life shows. Each part may hang on all of the past, by its size and spread; only its mean, given the past, has to be `u`. -/
lemma total_err (mY : ∀ t, Measurable (Y t)) (bY : ∀ t h, |Y t h| ≤ K)
    (fair : ∀ t (φ : Past S A O t → ℝ) (L : ℝ), Measurable φ → (∀ p, |φ p| ≤ L) → mean μ q π (t + 1) (fun h => φ h.1 * (Y t h - u)) = 0)
    (hs : ∀ t, mean μ q π (t + 1) (fun h => (Y t h - u) ^ 2) ≤ s ^ 2) : ∀ n : ℕ,
    mean μ q π n (fun h => total Y n h - n * u) = 0 ∧ mean μ q π n (fun h => (total Y n h - n * u) ^ 2) ≤ n * s ^ 2
  | 0 => by simp [total, mean]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := total_err mY bY fair hs n
    obtain ⟨mT, bT⟩ := total_ok mY bY n
    set M : Past S A O n → ℝ := fun h => total Y n h - n * u with hM
    have mM : Measurable M := mT.sub_const _
    have bM : ∀ h, |M h| ≤ n * K + n * |u| := fun h => (abs_sub _ _).trans (add_le_add (bT h) (by rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg n)]))
    have mX : Measurable fun h : Past S A O (n + 1) => Y n h - u := (mY n).sub_const _
    have bX : ∀ h, |Y n h - u| ≤ K + |u| := fun h => (abs_sub _ _).trans (add_le_add (bY n h) le_rfl)
    have mM' : Measurable fun h : Past S A O (n + 1) => M h.1 := mM.comp (past_meas n)
    have i1 := int_bd (μ := μ) (q := q) (π := π) mM' fun h => bM _
    have i2 := int_bd (μ := μ) (q := q) (π := π) mX bX
    have i3 := int_bd (μ := μ) (q := q) (π := π) (mM'.pow_const 2) (K := (n * K + n * |u|) ^ 2) fun h => by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bM _) 2
    have i4 := int_bd (μ := μ) (q := q) (π := π) (mX.pow_const 2) (K := (K + |u|) ^ 2) fun h => by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bX _) 2
    have i5 := int_bd (μ := μ) (q := q) (π := π) (mM'.mul mX) (K := (n * K + n * |u|) * (K + |u|)) fun h => by
      rw [Pi.mul_apply, abs_mul]; exact mul_le_mul (bM _) (bX _) (abs_nonneg _) ((abs_nonneg _).trans (bM h.1))
    have f1 := fair n M _ mM bM
    have f0 := fair n (fun _ => 1) 1 measurable_const (by simp)
    simp only [one_mul] at f0
    have e1 : (fun h : Past S A O (n + 1) => total Y (n + 1) h - (n + 1 : ℕ) * u) = fun h => M h.1 + (Y n h - u) := by
      funext h; rw [total, hM]; push_cast; ring
    have e2 : (fun h : Past S A O (n + 1) => (total Y (n + 1) h - (n + 1 : ℕ) * u) ^ 2) = fun h => (M h.1 ^ 2 + 2 * (M h.1 * (Y n h - u))) + (Y n h - u) ^ 2 := by
      funext h; rw [show total Y (n + 1) h - (n + 1 : ℕ) * u = M h.1 + (Y n h - u) from congrFun e1 h]; ring
    refine ⟨?_, ?_⟩
    · rw [e1, mean_add (a := fun h : Past S A O (n + 1) => M h.1) (b := fun h => Y n h - u) i1 i2, mean_past mM, h1, f0, add_zero]
    · have h3 : mean μ q π (n + 1) (fun h : Past S A O (n + 1) => 2 * (M h.1 * (Y n h - u))) = 0 := by
        have : mean μ q π (n + 1) (fun h : Past S A O (n + 1) => 2 * (M h.1 * (Y n h - u))) = 2 * mean μ q π (n + 1) (fun h => M h.1 * (Y n h - u)) := integral_const_mul _ _
        rw [this, f1, mul_zero]
      rw [e2, mean_add (a := fun h : Past S A O (n + 1) => M h.1 ^ 2 + 2 * (M h.1 * (Y n h - u))) (b := fun h => (Y n h - u) ^ 2) (i3.add (i5.const_mul 2)) i4,
        mean_add (a := fun h : Past S A O (n + 1) => M h.1 ^ 2) (b := fun h => 2 * (M h.1 * (Y n h - u))) i3 (i5.const_mul 2), h3, add_zero, mean_past (mM.pow_const 2)]
      push_cast; linarith [hs n]

/-- Laws of neighbouring scales differ by at most `δ`, so those of scales `j` apart by at most `j δ`. -/
lemma apart {w : ℕ → ℝ} {δ : ℝ} (h : ∀ k, |w (k + 1) - w k| ≤ δ) (k : ℕ) : ∀ j : ℕ, |w (k + j) - w k| ≤ j * δ
  | 0 => by simp
  | j + 1 => by
    have h1 := h (k + j)
    have h2 := apart h k j
    calc |w (k + (j + 1)) - w k| = |(w (k + j + 1) - w (k + j)) + (w (k + j) - w k)| := by congr 1; ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (by push_cast; linarith)

/-- **What sharing over scales buys.** `w k` is what follows a practice at scale `k`, in its own units, in the mean. The life holds `m` practices of the large scale `k + j`, and so `m b ^ j` of the scale `k`. The claim about the large one is the mean of what the small ones showed. Its squared error is at most `s ² / (m b ^ j) + (j δ) ²`: more samples, by the factor `b ^ j`, and a price for the difference of the scales. `δ / s` is a number that recorded lives show. -/
theorem shared {w : ℕ → ℝ} {δ : ℝ} (hδ : ∀ k, |w (k + 1) - w k| ≤ δ) {k j m b : ℕ} (hm : 0 < m) (hb : 0 < b) (mY : ∀ t, Measurable (Y t)) (bY : ∀ t h, |Y t h| ≤ K)
    (fair : ∀ t (φ : Past S A O t → ℝ) (L : ℝ), Measurable φ → (∀ p, |φ p| ≤ L) → mean μ q π (t + 1) (fun h => φ h.1 * (Y t h - w k)) = 0)
    (hs : ∀ t, mean μ q π (t + 1) (fun h => (Y t h - w k) ^ 2) ≤ s ^ 2) :
    mean μ q π (m * b ^ j) (fun h => (total Y (m * b ^ j) h / (m * b ^ j : ℕ) - w (k + j)) ^ 2) ≤ s ^ 2 / (m * b ^ j : ℕ) + (j * δ) ^ 2 := by
  set n := m * b ^ j with hn
  have n0 : (0 : ℝ) < n := by exact_mod_cast Nat.mul_pos hm (pow_pos hb j)
  obtain ⟨h1, h2⟩ := total_err mY bY fair hs n
  obtain ⟨mT, bT⟩ := total_ok mY bY n
  set M : Past S A O n → ℝ := fun h => total Y n h - n * w k with hM
  have mM : Measurable M := mT.sub_const _
  have bM : ∀ h, |M h| ≤ n * K + n * |w k| := fun h => (abs_sub _ _).trans (add_le_add (bT h) (by rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg n)]))
  have i1 := int_bd (μ := μ) (q := q) (π := π) mM bM
  have i3 := int_bd (μ := μ) (q := q) (π := π) (mM.pow_const 2) (K := (n * K + n * |w k|) ^ 2) fun h => by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bM _) 2
  have hP : IsProbabilityMeasure (life μ q π n) := life_prob n
  set e := w k - w (k + j) with he
  have e1 : (fun h : Past S A O n => (total Y n h / n - w (k + j)) ^ 2) = fun h => (M h ^ 2 * ((n : ℝ) ^ 2)⁻¹ + M h * (2 * e / n)) + e ^ 2 := by
    funext h
    have : total Y n h / n - w (k + j) = M h / n + e := by rw [hM, he]; field_simp; ring
    rw [this]; field_simp; ring
  have h3 : mean μ q π n (fun h => M h ^ 2 * ((n : ℝ) ^ 2)⁻¹) = mean μ q π n (fun h => M h ^ 2) * ((n : ℝ) ^ 2)⁻¹ := integral_mul_const _ _
  have h4 : mean μ q π n (fun h => M h * (2 * e / n)) = mean μ q π n M * (2 * e / n) := integral_mul_const _ _
  have h5 : mean μ q π n (fun _ => e ^ 2) = e ^ 2 := by simp [mean]
  rw [e1, mean_add (a := fun h => M h ^ 2 * ((n : ℝ) ^ 2)⁻¹ + M h * (2 * e / n)) (b := fun _ => e ^ 2) ((i3.mul_const _).add (i1.mul_const _)) (integrable_const _),
    mean_add (a := fun h => M h ^ 2 * ((n : ℝ) ^ 2)⁻¹) (b := fun h => M h * (2 * e / n)) (i3.mul_const _) (i1.mul_const _), h3, h4, h5, h1, zero_mul, add_zero]
  have h6 : e ^ 2 ≤ (j * δ) ^ 2 := by
    have := apart hδ k j
    rw [← sq_abs e, he, abs_sub_comm]; exact pow_le_pow_left₀ (abs_nonneg _) this 2
  have h7 : mean μ q π n (fun h => M h ^ 2) * ((n : ℝ) ^ 2)⁻¹ ≤ n * s ^ 2 * ((n : ℝ) ^ 2)⁻¹ := mul_le_mul_of_nonneg_right h2 (by positivity)
  have h8 : (n : ℝ) * s ^ 2 * ((n : ℝ) ^ 2)⁻¹ = s ^ 2 / n := by field_simp
  linarith

end Share

/-! ### How good the best guess is then -/

/-- **From the error of a claim to the chance of a good trial.** `ν` is the law of the things that can be practised, `r` their worth, `c` the claim, off by `ε` in the root mean square over `ν`. The learner takes only what is claimed at least `b`, by a law `ν'` that takes nothing more than `D` times as often as `ν`. What it takes is worth less than `b - g` with a chance of at most `D ε ² / g ²`. -/
theorem good_guess {Z : Type*} [MeasurableSpace Z] {ν ν' : Measure Z} {D : ℝ≥0∞} (hν : ν' ≤ D • ν) {r c : Z → ℝ} (mr : Measurable r) (mc : Measurable c) {b g ε : ℝ} (hg : 0 < g)
    (hb : ν' {z | c z < b} = 0) (hε : ∫⁻ z, ENNReal.ofReal ((c z - r z) ^ 2) ∂ν ≤ ENNReal.ofReal (ε ^ 2)) :
    ν' {z | r z < b - g} ≤ D * ENNReal.ofReal (ε ^ 2 / g ^ 2) := by
  have h1 : {z | r z < b - g} ⊆ {z | c z < b} ∪ {z | ENNReal.ofReal (g ^ 2) ≤ ENNReal.ofReal ((c z - r z) ^ 2)} := fun z hz => by
    by_cases h : c z < b
    · exact Or.inl h
    · refine Or.inr (ENNReal.ofReal_le_ofReal ?_)
      have h2 : g ≤ c z - r z := by have : r z < b - g := hz; linarith [not_lt.1 h]
      exact pow_le_pow_left₀ hg.le h2 2
  have g0 : ENNReal.ofReal (g ^ 2) ≠ 0 := (ENNReal.ofReal_pos.2 (pow_pos hg 2)).ne'
  have m1 : Measurable fun z => ENNReal.ofReal ((c z - r z) ^ 2) := ((mc.sub mr).pow_const 2).ennreal_ofReal
  calc _ ≤ ν' {z | c z < b} + ν' {z | ENNReal.ofReal (g ^ 2) ≤ ENNReal.ofReal ((c z - r z) ^ 2)} := (measure_mono h1).trans (measure_union_le _ _)
    _ ≤ D * ν {z | ENNReal.ofReal (g ^ 2) ≤ ENNReal.ofReal ((c z - r z) ^ 2)} := by rw [hb, zero_add]; exact hν _
    _ ≤ D * (ENNReal.ofReal (ε ^ 2) / ENNReal.ofReal (g ^ 2)) := by
      gcongr
      exact (meas_ge_le_lintegral_div m1.aemeasurable g0 ENNReal.ofReal_ne_top).trans (ENNReal.div_le_div_right hε _)
    _ = _ := by rw [ENNReal.ofReal_div_of_pos (pow_pos hg 2)]

/-! ### If the small leads to the large -/

/-- What is still to pay from step `k` on. -/
noncomputable def ahead (c p : ℕ → ℝ≥0∞) (K k : ℕ) : ℝ≥0∞ := ∑ i ∈ Finset.Ico k K, c i / p i

lemma ahead_step {c p : ℕ → ℝ≥0∞} {K k : ℕ} (h : k < K) : ahead c p K k = c k / p k + ahead c p K (k + 1) := Finset.sum_eq_sum_Ico_succ_bot h _

lemma ahead_anti {c p : ℕ → ℝ≥0∞} {K i j : ℕ} (h : i ≤ j) : ahead c p K j ≤ ahead c p K i := Finset.sum_le_sum_of_subset (Finset.Ico_subset_Ico_left h)

/-- **Steps add up, where one guess would multiply.** An act is a trial. `st` is how far the learner has come in this world: what it has found pays at the scale `st`. A trial at step `k` costs `c k`, and with a chance of at least `p k`, given all that was before, it finds what pays at the next scale. Then in the mean at most the sum of `c k / p k` is spent before step `K` is reached. That a guess at step `K` at once has the chance `∏ p k` only is not proved here, and `p` has to hold in every world and after every past. The learner need not know `p`, and no two scales need be alike. -/
theorem ladder {st : ∀ t, Θ × Past S A O t → ℕ} (mst : ∀ t, Measurable (st t)) {K : ℕ} {c p : ℕ → ℝ≥0∞} (hp : ∀ k, p k ≠ 0) (hp' : ∀ k, p k ≠ ⊤)
    (up : ∀ t x a o, st t x ≤ st (t + 1) (x.1, (x.2, (a, o))))
    (climb : ∀ t x, st t x < K → p (st t x) ≤ ∫⁻ a, q t (x, a) {o | st t x < st (t + 1) (x.1, (x.2, (a, o)))} ∂π t x.2) (N : ℕ) :
    ∑ t ∈ Finset.range N, ∫⁻ x, (if st t x < K then c (st t x) else 0) ∂life μ q π t ≤ ∫⁻ x, ahead c p K (st 0 x) ∂μ := by
  have mΦ : ∀ t, Measurable fun x => ahead c p K (st t x) := fun t => (measurable_from_top (f := ahead c p K)).comp (mst t)
  have mc : ∀ t, Measurable fun x => if st t x < K then c (st t x) else 0 := fun t => (measurable_from_top (f := fun k => if k < K then c k else 0)).comp (mst t)
  have step : ∀ t, ∫⁻ x, ahead c p K (st (t + 1) x) ∂life μ q π (t + 1) + ∫⁻ x, (if st t x < K then c (st t x) else 0) ∂life μ q π t ≤ ∫⁻ x, ahead c p K (st t x) ∂life μ q π t := fun t => by
    rw [lint_succ t (mΦ (t + 1)), ← lintegral_add_right _ (mc t)]
    refine lintegral_mono fun x => ?_
    by_cases hk : st t x < K
    swap
    · rw [ite_eq_right hk, add_zero]
      calc _ ≤ ∫⁻ a, ∫⁻ _, ahead c p K (st t x) ∂q t (x, a) ∂π t x.2 := lintegral_mono fun a => lintegral_mono fun o => ahead_anti (up t x a o)
        _ = _ := by simp
    rw [ite_eq_left hk]
    have hc := climb t x hk
    set k := st t x with hk'
    set X := c k / p k with hX
    have mS : MeasurableSet {y : A × O | k < st (t + 1) (x.1, (x.2, (y.1, y.2)))} := by
      have h1 : Measurable fun y : A × O => st (t + 1) (x.1, (x.2, (y.1, y.2))) := (mst (t + 1)).comp (Measurable.prodMk measurable_const (Measurable.prodMk measurable_const (by fun_prop)))
      exact h1 (measurableSet_Ioi (a := k))
    have mI : ∀ a, MeasurableSet {o | k < st (t + 1) (x.1, (x.2, (a, o)))} := fun a => mS.preimage (measurable_prodMk_left (x := a))
    have m1 : Measurable fun a => q t (x, a) {o | k < st (t + 1) (x.1, (x.2, (a, o)))} := by
      have := Kernel.measurable_kernel_prodMk_left (κ := (q t).comap (fun a : A => (x, a)) measurable_prodMk_left) mS
      simp only [Kernel.comap_apply] at this
      exact this
    have h1 : ∀ a, ∫⁻ o, ahead c p K (st (t + 1) (x.1, (x.2, (a, o)))) ∂q t (x, a) + X * q t (x, a) {o | k < st (t + 1) (x.1, (x.2, (a, o)))} ≤ ahead c p K k := fun a => by
      rw [← lintegral_indicator_one (mI a), ← lintegral_const_mul _ (measurable_one.indicator (mI a)), ← lintegral_add_right _ ((measurable_one.indicator (mI a)).const_mul _)]
      calc _ ≤ ∫⁻ _, ahead c p K k ∂q t (x, a) := lintegral_mono fun o => by
            by_cases ho : k < st (t + 1) (x.1, (x.2, (a, o)))
            · rw [Set.indicator_of_mem (show o ∈ {o | k < st (t + 1) (x.1, (x.2, (a, o)))} from ho), ahead_step hk, add_comm]
              simp only [Pi.one_apply, mul_one]
              gcongr; exact ahead_anti ho
            · rw [Set.indicator_of_notMem (show o ∉ {o | k < st (t + 1) (x.1, (x.2, (a, o)))} from ho), mul_zero, add_zero]
              exact ahead_anti (up t x a o)
        _ = _ := by simp
    have h2 : c k ≤ ∫⁻ a, X * q t (x, a) {o | k < st (t + 1) (x.1, (x.2, (a, o)))} ∂π t x.2 := by
      rw [lintegral_const_mul _ m1]
      calc c k = X * p k := (ENNReal.div_mul_cancel (hp k) (hp' k)).symm
        _ ≤ _ := by gcongr
    calc _ ≤ ∫⁻ a, ∫⁻ o, ahead c p K (st (t + 1) (x.1, (x.2, (a, o)))) ∂q t (x, a) ∂π t x.2 + ∫⁻ a, X * q t (x, a) {o | k < st (t + 1) (x.1, (x.2, (a, o)))} ∂π t x.2 := by gcongr
      _ = ∫⁻ a, (∫⁻ o, ahead c p K (st (t + 1) (x.1, (x.2, (a, o)))) ∂q t (x, a) + X * q t (x, a) {o | k < st (t + 1) (x.1, (x.2, (a, o)))}) ∂π t x.2 := (lintegral_add_right _ (m1.const_mul _)).symm
      _ ≤ ∫⁻ _, ahead c p K k ∂π t x.2 := lintegral_mono h1
      _ = _ := by simp
  have all : ∀ N, ∫⁻ x, ahead c p K (st N x) ∂life μ q π N + ∑ t ∈ Finset.range N, ∫⁻ x, (if st t x < K then c (st t x) else 0) ∂life μ q π t ≤ ∫⁻ x, ahead c p K (st 0 x) ∂μ := fun N => by
    induction N with
    | zero => rw [Finset.range_zero, Finset.sum_empty, add_zero]; exact le_rfl
    | succ N ih =>
      rw [Finset.sum_range_succ, add_comm (∑ t ∈ Finset.range N, _), ← add_assoc]
      exact (add_le_add_left (step N) _).trans ih
  exact le_add_self.trans (all N)

/-- With scales that double and the same chance `p` at each, all that is spent is `1 / p` times twice the cost of the largest: the small steps together cost no more than the last. -/
theorem doubling {τ p : ℝ≥0∞} (K : ℕ) : ahead (fun k => τ * 2 ^ k) (fun _ => p) K 0 ≤ τ * 2 ^ K / p := by
  rw [ahead, Nat.Ico_zero_eq_range]
  induction K with
  | zero => simp
  | succ K ih => rw [Finset.sum_range_succ, pow_succ, mul_two, mul_add, ENNReal.add_div]; gcongr

/-! ### When the large scale differs -/

/-- **What is given up before it pays leaves no trace.** `q` and `q₀` are alike until something of `R` is done, a practice of the large scale carried on past its wait, say. A policy that never does it, having seen what it has seen, has the very same law of lives in both. So nothing in its life, at any scale, says which of the two it lives in. -/
theorem no_trace {q₀ : World Θ S A O} [∀ t, IsMarkovKernel (q₀ t)] {R : ∀ t, Set ((Θ × Past S A O t) × A)} (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = q₀ t y)
    (stop : ∀ t, ∀ x ∉ Loud R t, π t x.2 {a | (x, a) ∈ R t} = 0) : ∀ t, life μ q π t = life μ q₀ π t ∧ life μ q π t (Loud R t) = 0
  | 0 => ⟨rfl, by simp [Loud]⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := no_trace hR hq stop t
    have h3 : ∀ᵐ x ∂life μ q π t, x ∉ Loud R t := measure_eq_zero_iff_ae_notMem.1 h2
    refine ⟨Measure.ext_of_lintegral _ fun f hf => ?_, ?_⟩
    · rw [lint_succ t hf, lint_succ t hf, ← h1]
      refine lintegral_congr_ae (h3.mono fun x hx => ?_)
      have h4 : ∀ᵐ a ∂π t x.2, (x, a) ∉ R t := measure_eq_zero_iff_ae_notMem.1 (stop t x hx)
      exact lintegral_congr_ae (h4.mono fun a ha => by beta_reduce; rw [hq t (x, a) hx ha])
    · have hL := loud_meas hR (t + 1)
      rw [← lintegral_indicator_one hL, lint_succ t (measurable_one.indicator hL)]
      rw [lintegral_eq_zero_iff' (inner_meas' t (inner_meas t (measurable_one.indicator hL))).aemeasurable]
      refine h3.mono fun x hx => ?_
      have h4 : ∀ᵐ a ∂π t x.2, (x, a) ∉ R t := measure_eq_zero_iff_ae_notMem.1 (stop t x hx)
      refine (lintegral_congr_ae (h4.mono fun a ha => ?_)).trans lintegral_zero
      have h5 : ∀ o, (Loud R (t + 1)).indicator (1 : Θ × Past S A O (t + 1) → ℝ≥0∞) (x.1, (x.2, (a, o))) = 0 := fun o => Set.indicator_of_notMem (show ¬(x ∈ Loud R t ∨ (x, a) ∈ R t) from fun h => h.elim hx ha) _
      simp only [h5, lintegral_zero]
end Scales
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Scales.shared
#print axioms Bamdp.WholeLife.Scales.good_guess
#print axioms Bamdp.WholeLife.Scales.ladder
#print axioms Bamdp.WholeLife.Scales.doubling
#print axioms Bamdp.WholeLife.Scales.no_trace
