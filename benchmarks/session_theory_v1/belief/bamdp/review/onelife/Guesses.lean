import BamdpDrawLaw
import BamdpBodyKnown

/-!
Reader's additions to `BamdpFewDraws` and `BamdpBodyKnown`.
* `few_guesses`, `few_guesses_body`: not the best single guess but the best `t / τ` guesses together bound the chance. Counts a cap at 1, wants that are good independently, and lists with one good guess and nothing behind it.
* `needed_high`: from half of the gain on the bound of `needed` is too weak: `p ≥ 1 / (2 (1 - φ) m + 1 / τ)`.
* `few_acts`: `τ` may differ between wants and worlds and need not be known.
* `nats`, `leak`: if acts before the first good trial show a little, the bound moves a little.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Reader
open FewDraws
universe u

section One
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {σ : Measure S} [IsProbabilityMeasure σ] {κ : Kernel S Θ} [IsMarkovKernel κ] {q : World Θ S A O} [∀ t, IsMarkovKernel (q t)] {r : ∀ t, Kernel (Past S A O t × A) O} [∀ t, IsMarkovKernel (r t)]
  {π : Policy S A O} [∀ t, IsMarkovKernel (π t)] {R : ∀ t, Set ((Θ × Past S A O t) × A)} {Z : Type*} (kind : ∀ t, Past S A O t × A → Z)

open Classical in
/-- What was practised often enough: at most `t / τ` things, and one of them is good if the world has spoken. -/
lemma heard {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) (t : ℕ) (h : Past S A O t) :
    ∃ J : Finset Z, J.card ≤ t / τ ∧ ∀ θ, (θ, h) ∈ Loud R t → ∃ z ∈ J, Good θ z := by
  have h1 : ∀ t (x : Θ × Past S A O t), x ∈ Loud R t → ∃ z, Good x.1 z ∧ τ ≤ (seq kind t x.2).count z := fun t => by
    induction t with
    | zero => intro x hx; exact absurd hx (Set.notMem_empty _)
    | succ t ih =>
      rintro x (hx | hx)
      · obtain ⟨z, h2, h3⟩ := ih _ hx
        exact ⟨z, h2, h3.trans (List.count_le_count_cons ..)⟩
      · obtain ⟨h2, h3⟩ := hs t _ hx
        exact ⟨_, h2, by rw [seq, List.count_cons_self]; exact h3⟩
  refine ⟨(seq kind t h).toFinset.filter fun z => τ ≤ (seq kind t h).count z, (Nat.le_div_iff_mul_le hτ).2 ?_, fun θ hθ => ?_⟩
  · set J := (seq kind t h).toFinset.filter fun z => τ ≤ (seq kind t h).count z
    calc J.card * τ = ∑ _z ∈ J, τ := by simp
      _ ≤ ∑ z ∈ J, (seq kind t h).count z := Finset.sum_le_sum fun z hz => (Finset.mem_filter.1 hz).2
      _ ≤ ∑ z ∈ (seq kind t h).toFinset, (seq kind t h).count z := Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
      _ = t := by rw [List.sum_toFinset_count_eq_length, seq_len]
  · obtain ⟨z, h4, h5⟩ := h1 t _ hθ
    exact ⟨z, Finset.mem_filter.2 ⟨List.mem_toFinset.2 (List.count_pos_iff.1 (hτ.trans_le h5)), h5⟩, h4⟩

/-- A bound for every past is a bound for the life. -/
lemma by_past (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {t : ℕ} {f : S → ℝ≥0∞} (mf : Measurable f)
    (h : ∀ p : Past S A O t, κ (root t p) {θ | (θ, p) ∈ Loud R t} ≤ f (root t p)) : life (known σ κ) q π t (Loud R t) ≤ ∫⁻ s, f s ∂σ := by
  rw [tested hR hq, ← root_law (κ := κ) (q := blank r) (π := π) t mf]
  exact lintegral_mono fun x => h x.2

open Classical in
/-- **Not the best guess but the best guesses.** `b s j` bounds the chance that one of any `j` things is good. -/
theorem few_guesses (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1)
    {b : S → ℕ → ℝ≥0∞} (mb : ∀ j, Measurable fun s => b s j) (hm : ∀ s, Monotone (b s)) (hb : ∀ s (J : Finset Z), κ s {θ | ∃ z ∈ J, Good θ z} ≤ b s J.card) (t : ℕ) :
    life (known σ κ) q π t (Loud R t) ≤ ∫⁻ s, b s (t / τ) ∂σ :=
  by_past hR hq (mb _) fun p => by
    obtain ⟨J, h1, h2⟩ := heard kind hτ hs t p
    exact ((measure_mono fun θ hθ => h2 θ hθ).trans (hb _ J)).trans (hm _ h1)

lemma single {Good : Θ → Z → Prop} {P : S → ℝ≥0∞} (hP : ∀ s z, κ s {θ | Good θ z} ≤ P s) (s : S) (J : Finset Z) : κ s {θ | ∃ z ∈ J, Good θ z} ≤ min 1 (J.card * P s) := by
  refine le_min prob_le_one ?_
  have h : {θ | ∃ z ∈ J, Good θ z} = ⋃ z ∈ J, {θ | Good θ z} := by ext; simp
  rw [h]
  refine (measure_biUnion_finset_le _ _).trans ((Finset.sum_le_sum fun z _ => hP s z).trans (by simp))

open Classical in
/-- With the single guess, but a chance is at most 1. -/
theorem few_draws_cap (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S → ℝ≥0∞} (mP : Measurable P) (hP : ∀ s z, κ s {θ | Good θ z} ≤ P s) (t : ℕ) :
    life (known σ κ) q π t (Loud R t) ≤ ∫⁻ s, min 1 ((t / τ : ℕ) * P s) ∂σ :=
  few_guesses kind hR hq hτ hs (b := fun s j => min 1 (j * P s)) (fun j => measurable_const.min (mP.const_mul _)) (fun s i j h => by beta_reduce; gcongr) (single hP) t

/-- Pay, from any bound of the chance to have heard the world. -/
lemma pay_of (hR : ∀ t, MeasurableSet (R t)) {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] {g : ∀ t, Θ × Past S A O (t + 1) → ℝ≥0∞} {u G : ℝ≥0∞} (h0 : ∀ t x, x ∉ Loud R (t + 1) → g t x ≤ u) (h1 : ∀ t x, g t x ≤ u + G)
    {c : ℕ → ℝ≥0∞} (hc : ∀ t, life μ q π (t + 1) (Loud R (t + 1)) ≤ c t) (N : ℕ) : ∑ t ∈ Finset.range N, ∫⁻ x, g t x ∂life μ q π (t + 1) ≤ N * u + G * ∑ t ∈ Finset.range N, c t := by
  classical
  have h2 : ∀ t, ∫⁻ x, g t x ∂life μ q π (t + 1) ≤ u + G * c t := fun t => by
    have hL := loud_meas hR (t + 1)
    have p1 : IsProbabilityMeasure (life μ q π (t + 1)) := life_prob (t + 1)
    calc _ ≤ ∫⁻ x, (u + G * (Loud R (t + 1)).indicator 1 x) ∂life μ q π (t + 1) := lintegral_mono fun x => by
          by_cases hx : x ∈ Loud R (t + 1)
          · simpa [hx] using h1 t x
          · simpa [hx] using h0 t x hx
      _ = u + G * life μ q π (t + 1) (Loud R (t + 1)) := by
        rw [lintegral_add_left measurable_const, lintegral_const_mul _ (measurable_one.indicator hL), lintegral_indicator_one hL]; simp
      _ ≤ _ := by gcongr; exact hc t
  refine (Finset.sum_le_sum fun t _ => h2 t).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]; simp

/-- `min 1 (c t)` summed: at least `1 / (2 c) - 1 / 2` is lost. -/
lemma capped {c : ℝ} (hc : 0 < c) {N : ℕ} (hN : 1 ≤ c * N) : ∑ t ∈ Finset.range N, min 1 (c * (t + 1)) ≤ N - (1 / (2 * c) - 1 / 2) := by
  set k := ⌊1 / c⌋₊ with hk
  have h1 : (k : ℝ) ≤ 1 / c := Nat.floor_le (by positivity)
  have h2 : 1 / c < k + 1 := Nat.lt_floor_add_one _
  have h3 : k ≤ N := by
    have : (k : ℝ) ≤ N := h1.trans (by rw [div_le_iff₀ hc]; linarith)
    exact_mod_cast this
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le h3
  have h4 : ∀ m : ℕ, ∑ t ∈ Finset.range m, c * ((t : ℝ) + 1) = c * (m * (m + 1) / 2) := fun m => by
    induction m with
    | zero => simp
    | succ m ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  rw [Finset.sum_range_add]
  have h5 : ∑ t ∈ Finset.range k, min 1 (c * ((t : ℝ) + 1)) ≤ c * (k * (k + 1) / 2) := (Finset.sum_le_sum fun t _ => min_le_right _ _).trans_eq (h4 k)
  have h6 : ∑ t ∈ Finset.range n, min 1 (c * (((k + t : ℕ) : ℝ) + 1)) ≤ n := (Finset.sum_le_sum fun t _ => min_le_left _ _).trans (by simp)
  have h7 : c * (k * (k + 1) / 2) ≤ k - (1 / (2 * c) - 1 / 2) := by
    obtain ⟨f, hf⟩ : ∃ f, 1 / c = k + f := ⟨1 / c - k, by ring⟩
    have f0 : 0 ≤ f := by linarith
    have f1 : f < 1 := by linarith
    have hkf : 0 < (k : ℝ) + f := by rw [← hf]; positivity
    have hc' : c = 1 / (k + f) := by rw [← hf]; simp
    have h8 : 1 / (2 * c) = (k + f) / 2 := by rw [← hf]; ring
    rw [h8, hc', ← sub_nonneg]
    have : (k : ℝ) - ((k + f) / 2 - 1 / 2) - 1 / (k + f) * (k * (k + 1) / 2) = (f * (1 - f)) / (2 * (k + f)) := by field_simp; ring
    rw [this]; exact div_nonneg (mul_nonneg f0 (by linarith)) (by linarith)
  push_cast at h6 ⊢
  linarith

open Classical in
/-- **From half of the gain on.** `needed` says `p ≥ 2 φ τ / (N + 1)`, less than what is needed when `φ > 1/2`: it lets the chance to have found it exceed 1. With the cap: `p ≥ τ / (2 (1 - φ) N + 1)`. -/
theorem needed_high (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {p : ℝ} (hP : ∀ s z, κ s {θ | Good θ z} ≤ ENNReal.ofReal p)
    {g : ∀ t, Θ × Past S A O (t + 1) → ℝ≥0∞} {u G : ℝ≥0∞} {φ : ℝ} (hφ0 : 0 ≤ φ) (hu : u ≠ ⊤) (hG : G ≠ 0) (hG' : G ≠ ⊤) (h0 : ∀ t x, x ∉ Loud R (t + 1) → g t x ≤ u) (h1 : ∀ t x, g t x ≤ u + G) {N : ℕ} (hN : τ ≤ p * N)
    (hφ : N * u + ENNReal.ofReal φ * (N * G) ≤ ∑ t ∈ Finset.range N, ∫⁻ x, g t x ∂life (known σ κ) q π (t + 1)) : τ ≤ (2 * (1 - φ) * N + 1) * p := by
  have hτ' : (0 : ℝ) < τ := by exact_mod_cast hτ
  have p0 : 0 < p := pos_of_mul_pos_left (hτ'.trans_le hN) (Nat.cast_nonneg N)
  have c0 : 0 < p / τ := div_pos p0 hτ'
  have h2 := hφ.trans (pay_of hR h0 h1 (c := fun t => ENNReal.ofReal (min 1 (p / τ * (t + 1)))) (fun t => by
    refine (few_draws_cap kind hR hq hτ hs (P := fun _ => ENNReal.ofReal p) measurable_const hP (t + 1)).trans ?_
    rw [lintegral_const, measure_univ, mul_one, ENNReal.ofReal_min, ENNReal.ofReal_one]
    refine min_le_min le_rfl ?_
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have h3 : (((t + 1) / τ : ℕ) : ℝ) ≤ (t + 1) / τ := by have := Nat.cast_div_le (α := ℝ) (m := t + 1) (n := τ); push_cast at this; exact this
    calc _ ≤ ((t : ℝ) + 1) / τ * p := mul_le_mul_of_nonneg_right h3 p0.le
      _ = _ := by ring) N)
  have h3 := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top N) hu)).1 h2
  rw [show ENNReal.ofReal φ * (N * G) = G * (ENNReal.ofReal φ * N) by ring, ENNReal.mul_le_mul_iff_right hG hG', ← ENNReal.ofReal_sum_of_nonneg fun t _ => le_min zero_le_one (by positivity), ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hφ0,
    ENNReal.ofReal_le_ofReal_iff (Finset.sum_nonneg fun t _ => le_min zero_le_one (by positivity))] at h3
  have h4 := h3.trans (capped c0 (N := N) (by rw [div_mul_eq_mul_div, le_div_iff₀ hτ']; linarith))
  have h5 : 1 / (2 * (p / τ)) = τ / (2 * p) := by field_simp
  rw [h5] at h4
  have h6 : τ / (2 * p) ≤ (1 - φ) * N + 1 / 2 := by linarith
  rw [div_le_iff₀ (by linarith)] at h6
  linarith

open Classical in
/-- **`τ` may differ from want to want and from world to world, and nobody need know it.** `By θ z n`: in the world `θ` the want `z` speaks within `n` practices. If that has a chance of at most `n ρ` for each single `z` and `n`, then `t` acts make the world speak with a chance of at most `t ρ`. With one `τ`, `ρ = P / τ`. -/
theorem few_acts (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = blank r t y) {By : Θ → Z → ℕ → Prop} (hB : ∀ θ z, Monotone (By θ z))
    (hs : ∀ t y, y ∈ R t → By y.1.1 (kind t (y.1.2, y.2)) ((seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1)) {ρ : S → ℝ≥0∞} (mρ : Measurable ρ) (hρ : ∀ s z n, 0 < n → κ s {θ | By θ z n} ≤ n * ρ s) (t : ℕ) :
    life (known σ κ) q π t (Loud R t) ≤ t * ∫⁻ s, ρ s ∂σ := by
  have h1 : ∀ t (x : Θ × Past S A O t), x ∈ Loud R t → ∃ z ∈ seq kind t x.2, By x.1 z ((seq kind t x.2).count z) := fun t => by
    induction t with
    | zero => intro x hx; exact absurd hx (Set.notMem_empty _)
    | succ t ih =>
      rintro x (hx | hx)
      · obtain ⟨z, h2, h3⟩ := ih _ hx
        exact ⟨z, List.mem_cons_of_mem _ h2, hB _ _ (List.count_le_count_cons ..) h3⟩
      · exact ⟨_, List.mem_cons_self .., by rw [seq, List.count_cons_self]; exact hs t _ hx⟩
  rw [← lintegral_const_mul _ mρ]
  refine by_past hR hq (mρ.const_mul _) fun p => ?_
  calc _ ≤ κ (root t p) (⋃ z ∈ (seq kind t p).toFinset, {θ | By θ z ((seq kind t p).count z)}) := measure_mono fun θ hθ => by
        obtain ⟨z, h4, h5⟩ := h1 t _ hθ
        exact Set.mem_biUnion (Finset.mem_coe.2 (List.mem_toFinset.2 h4)) h5
    _ ≤ ∑ z ∈ (seq kind t p).toFinset, κ (root t p) {θ | By θ z ((seq kind t p).count z)} := measure_biUnion_finset_le _ _
    _ ≤ ∑ z ∈ (seq kind t p).toFinset, ((seq kind t p).count z : ℝ≥0∞) * ρ (root t p) := Finset.sum_le_sum fun z hz => hρ _ _ _ (List.count_pos_iff.2 (List.mem_toFinset.1 hz))
    _ = t * ρ (root t p) := by rw [← Finset.sum_mul, ← Nat.cast_sum, List.sum_toFinset_count_eq_length, seq_len]

/-! ### If wrong trials show a little -/

variable {q₀ : World Θ S A O} [∀ t, IsMarkovKernel (q₀ t)] {ℓ : ∀ t, ((Θ × Past S A O t) × A) × O → ℝ}

/-- Two worlds whose lives differ by `∑ c t` nats: the best that nats can say of a goal, for every `v`. The sup over `v` is the binary form `kl (Q E, P E) ≤ ∑ c t`. -/
theorem nats {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] (mℓ : ∀ t, Measurable (ℓ t)) (pℓ : ∀ t y, 0 < ℓ t y) (hq : ∀ t y, q t y = (q₀ t y).withDensity fun o => ENNReal.ofReal (ℓ t (y, o))) {n : ℕ} {c : ℕ → ℝ}
    (hi : ∀ t < n, Integrable (fun x : Θ × Past S A O (t + 1) => Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2))) (life μ q π (t + 1)))
    (hc : ∀ t < n, ∫ x, Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) ∂life μ q π (t + 1) ≤ c t)
    {E : Set (Θ × Past S A O n)} (mE : MeasurableSet E) {v : ℝ} (hv : 0 ≤ v) :
    v * (life μ q π n).real E ≤ ∑ t ∈ Finset.range n, c t + Real.log (1 + (Real.exp v - 1) * (life μ q₀ π n).real E) := by
  classical
  set Q := life μ q π n with hQ
  set P0 := life μ q₀ π n with hP0
  have pQ : IsProbabilityMeasure Q := life_prob n
  have pP : IsProbabilityMeasure P0 := life_prob n
  have hlog : ∀ t ≤ n, Integrable (fun x => Real.log (evid ℓ t x)) (life μ q π t) ∧ ∫ x, Real.log (evid ℓ t x) ∂life μ q π t ≤ ∑ s ∈ Finset.range t, c s := fun t => by
    induction t with
    | zero => intro _; simp [evid]
    | succ t ih =>
      intro ht
      obtain ⟨i1, h1⟩ := ih (by omega)
      have hp : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := by fun_prop
      have ml : Measurable fun x => Real.log (evid ℓ t x) := (evid_meas mℓ t).log
      rw [← life_past t] at i1 h1
      have i2 : Integrable (fun x : Θ × Past S A O (t + 1) => Real.log (evid ℓ t (x.1, x.2.1))) (life μ q π (t + 1)) := (integrable_map_measure ml.aestronglyMeasurable hp.aemeasurable).1 i1
      rw [integral_map hp.aemeasurable ml.aestronglyMeasurable] at h1
      have e1 : (fun x : Θ × Past S A O (t + 1) => Real.log (evid ℓ (t + 1) x)) = fun x => Real.log (evid ℓ t (x.1, x.2.1)) + Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) := by
        funext x; rw [evid, Real.log_mul (evid_pos pℓ t _).ne' (pℓ t _).ne']
      rw [e1, Finset.sum_range_succ]
      exact ⟨i2.add (hi t ht), by rw [integral_add i2 (hi t ht)]; exact add_le_add h1 (hc t ht)⟩
  obtain ⟨iL, hL⟩ := hlog n le_rfl
  have ev0 : 0 ≤ Real.exp v - 1 := sub_nonneg.2 (Real.one_le_exp hv)
  set w : Θ × Past S A O n → ℝ := fun x => 1 + (Real.exp v - 1) * E.indicator 1 x with hw
  set z := 1 + (Real.exp v - 1) * P0.real E with hz
  have z0 : 0 < z := by have := mul_nonneg ev0 (measureReal_nonneg (μ := P0) (s := E)); rw [hz]; linarith
  have iI : ∀ (m : Measure (Θ × Past S A O n)) [IsProbabilityMeasure m], Integrable (E.indicator (1 : Θ × Past S A O n → ℝ)) m := fun m _ => (integrable_const (1 : ℝ)).indicator mE
  have mE' := (evid_meas mℓ n).ennreal_ofReal
  have hfin : ∀ᵐ x ∂P0, ENNReal.ofReal (evid ℓ n x) < ⊤ := Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  have e2 : (fun x => (ENNReal.ofReal (evid ℓ n x)).toReal • (w x / evid ℓ n x)) = w := by
    funext x; rw [ENNReal.toReal_ofReal (evid_pos pℓ n x).le, smul_eq_mul, mul_div_cancel₀ _ (evid_pos pℓ n x).ne']
  have iw : Integrable w P0 := (integrable_const 1).add ((iI P0).const_mul _)
  have hQP : Q = P0.withDensity fun x => ENNReal.ofReal (evid ℓ n x) := BodyKnown.evid_life mℓ pℓ hq n
  have i3 : Integrable (fun x => w x / evid ℓ n x) Q := by
    rw [hQP, integrable_withDensity_iff_integrable_smul' mE' hfin, e2]; exact iw
  have h3 : ∫ x, w x / evid ℓ n x ∂Q = z := by
    rw [hQP, integral_withDensity_eq_integral_toReal_smul mE' hfin, e2, hw, integral_add (integrable_const _) ((iI P0).const_mul _), integral_const_mul, integral_indicator_one mE]
    simp [hz]
  have h6 : ∀ x, v * E.indicator 1 x ≤ Real.log (evid ℓ n x) + (w x / evid ℓ n x / z + (Real.log z - 1)) := fun x => by
    have he := evid_pos pℓ n x
    have hw0 : 0 < w x := by
      have : 0 ≤ (Real.exp v - 1) * E.indicator 1 x := mul_nonneg ev0 (Set.indicator_nonneg (fun _ _ => zero_le_one) _)
      rw [hw]; beta_reduce; linarith
    have h7 := Real.log_le_sub_one_of_pos (div_pos (div_pos hw0 he) z0)
    rw [Real.log_div (div_pos hw0 he).ne' z0.ne', Real.log_div hw0.ne' he.ne'] at h7
    have h8 : v * E.indicator 1 x = Real.log (w x) := by
      by_cases hx : x ∈ E <;> simp [hw, hx]
    linarith
  have h9 := integral_mono ((iI Q).const_mul v) (iL.add ((i3.div_const z).add (integrable_const (Real.log z - 1)))) h6
  rw [integral_const_mul, integral_indicator_one mE] at h9
  have h10 : ∫ x, (Real.log (evid ℓ n x) + (w x / evid ℓ n x / z + (Real.log z - 1))) ∂Q = ∫ x, Real.log (evid ℓ n x) ∂Q + Real.log z := by
    rw [integral_add iL (g := fun x => w x / evid ℓ n x / z + (Real.log z - 1)) ((i3.div_const z).add (integrable_const _)), integral_add (i3.div_const z) (integrable_const _), integral_div, h3, div_self z0.ne']
    simp
    rfl
  have h11 : v * Q.real E ≤ ∫ x, (Real.log (evid ℓ n x) + (w x / evid ℓ n x / z + (Real.log z - 1))) ∂Q := h9
  linarith

open Classical in
/-- **If wrong trials show a little, the bound moves a little.** `q₀` is a world as `few_draws` has it, `q` one that also shows something before and beside the first good trial: `∑ c t` nats in the mean over the life. With `p` the bound of `few_draws` for `n` acts, `kl (chance to have heard, p) ≤ ∑ c t`, here in the form for all `v`. -/
theorem leak (hR : ∀ t, MeasurableSet (R t)) (h₀ : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q₀ t y = blank r t y) {Good : Θ → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1) {P : S → ℝ≥0∞} (mP : Measurable P) (hP : ∀ s z, κ s {θ | Good θ z} ≤ P s)
    (mℓ : ∀ t, Measurable (ℓ t)) (pℓ : ∀ t y, 0 < ℓ t y) (hq : ∀ t y, q t y = (q₀ t y).withDensity fun o => ENNReal.ofReal (ℓ t (y, o))) {n : ℕ} {c : ℕ → ℝ}
    (hi : ∀ t < n, Integrable (fun x : Θ × Past S A O (t + 1) => Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2))) (life (known σ κ) q π (t + 1)))
    (hc : ∀ t < n, ∫ x, Real.log (ℓ t (((x.1, x.2.1), x.2.2.1), x.2.2.2)) ∂life (known σ κ) q π (t + 1) ≤ c t)
    {p : ℝ} (hp0 : 0 ≤ p) (hp : (n / τ : ℕ) * ∫⁻ s, P s ∂σ ≤ ENNReal.ofReal p) {v : ℝ} (hv : 0 ≤ v) :
    v * (life (known σ κ) q π n).real (Loud R n) ≤ ∑ t ∈ Finset.range n, c t + Real.log (1 + (Real.exp v - 1) * p) := by
  have h1 : (life (known σ κ) q₀ π n).real (Loud R n) ≤ p := ENNReal.toReal_le_of_le_ofReal hp0 ((few_draws kind hR h₀ hτ hs mP hP n).trans hp)
  have ev0 : 0 ≤ Real.exp v - 1 := sub_nonneg.2 (Real.one_le_exp hv)
  refine (nats mℓ pℓ hq hi hc (loud_meas hR n) hv).trans (add_le_add le_rfl (Real.log_le_log ?_ ?_))
  · have := mul_nonneg ev0 (measureReal_nonneg (μ := life (known σ κ) q₀ π n) (s := Loud R n)); linarith
  · have := mul_le_mul_of_nonneg_left h1 ev0; linarith
end One

section Body
variable {M W S A O : Type u} [mM : MeasurableSpace M] [mW : MeasurableSpace W] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {ρ : Measure (S × M)} [IsProbabilityMeasure ρ] {κ : Kernel (S × M) W} [IsMarkovKernel κ] {q : World (M × W) S A O} [∀ t, IsMarkovKernel (q t)]
  {r : World M S A O} [∀ t, IsMarkovKernel (r t)] {π : Policy S A O} [∀ t, IsMarkovKernel (π t)]
  {R : ∀ t, Set (((M × W) × Past S A O t) × A)} {Z : Type*} (kind : ∀ t, Past S A O t × A → Z)

open Classical in
/-- The same with the body known. The mean over bodies is of a capped chance, so a few bodies in which all is known do not make up for the rest. -/
theorem few_guesses_body (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = BodyKnown.bare r t y) {Good : M × W → Z → Prop} {τ : ℕ} (hτ : 0 < τ)
    (hs : ∀ t y, y ∈ R t → Good y.1.1 (kind t (y.1.2, y.2)) ∧ τ ≤ (seq kind t y.1.2).count (kind t (y.1.2, y.2)) + 1)
    {b : S × M → ℕ → ℝ≥0∞} (mb : ∀ j, Measurable fun y => b y j) (hm : ∀ y, Monotone (b y)) (hb : ∀ y (J : Finset Z), κ y {w | ∃ z ∈ J, Good (y.2, w) z} ≤ b y J.card) (t : ℕ) :
    life (BodyKnown.born ρ κ) q π t (Loud R t) ≤ ∫⁻ y, b y (t / τ) ∂ρ := by
  rw [BodyKnown.tested hR hq, ← BodyKnown.root_law (κ := κ) (q := BodyKnown.bare r) (π := π) t (mb _)]
  refine lintegral_mono fun x => ?_
  obtain ⟨J, h1, h2⟩ := heard kind hτ hs t x.2
  exact ((measure_mono fun w hw => h2 (x.1.1, w) hw).trans (hb (root t x.2, x.1.1) J)).trans (hm _ h1)
end Body
end Reader
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Reader.few_guesses
#print axioms Bamdp.WholeLife.Reader.few_draws_cap
#print axioms Bamdp.WholeLife.Reader.needed_high
#print axioms Bamdp.WholeLife.Reader.few_acts
#print axioms Bamdp.WholeLife.Reader.nats
#print axioms Bamdp.WholeLife.Reader.leak
#print axioms Bamdp.WholeLife.Reader.few_guesses_body
