import BamdpGrowth
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# What practice of one way does for the others

`BamdpGrowth` lets a way grow by its own acts only. Here an act of `a` may teach `b`. The setting of the first part is `BamdpWholeLife`: any world, any policy that lives, any learner that reads the life.

**What another's life can teach.**
* `must_go`: let what is learnt of `b` hang on `D`, a part of its way (states and acts), and take `n` times `D`. Then a life teaches it only if it does `D` itself, `(1 - 2 δ) n` times in the mean, with `δ` the error. So one act of `a` counts for `b` at most as often as `a` does `D`, for **each** part `D` that `b` needs. How it got there does not matter: one life may do one part and another life the next.
* `slips`, `closed`: if all that isn't done as `b` would do it slips back, a policy that goes on like `b` with chance at most `κ` is `j` steps beyond the parting with chance at most `(κ / (1 - κ)) ^ j`. Then a stream of `N` acts teaches what lies there only if `(1 - 2 δ) n ≤ N (κ / (1 - κ)) ^ j`: for `κ < 1/2` the spillover falls exponentially with the length that has to be kept up.
  Where what was reached stays, or is come by in another way, nothing of the kind holds: a chain of `j` steps, each found with chance `p`, is climbed in `j / p` acts (`BamdpScales.ladder`).

**The stream that teaches all.** `k a b` is what an act of `a` teaches `b`, over any two spaces.
* `no_better`: whatever the law of acts, some way is taught at most `C` an act, if there is a law of ways of which no act teaches more than `C`. `drawn`: acts drawn from `ν` teach every way `σ m`, if a share `m` of them teaches it `σ`.
* `features`: if ways share `d` features linearly, the worst one is known no better than `d / n` after `n` acts, whatever they are, so what counts is `d` and not the number of ways.
* `alone`: one way lived alone teaches no more than what it teaches the one it teaches least; a share `ε` of a stream that teaches all keeps `ε` of what that teaches.

**Breadth.** `all_at_once`: if each act teaches each way at least `σ`, after `n / σ` acts of any kind all have grown by `n`, and who then does what pays most earns at least what the best of them pays then. The number of ways, or `1 / ν E`, is gone.

What it does not say.
* `D` is part of `b`'s need by assumption; a likeness that is known beforehand can stand in for data (`shown_and_hidden`: no life shows if it is true).
* The spillover is about data. What a network does with it takes updates on `b` as well, and those are shared among all ways.
* `k` is additive here. If a way needs several parts, its growth is that of the part taught least, and acts that each teach one part are worth more together than their `k` says.
* `all_at_once` takes for granted that who has grown most is seen without trying each; else each needs a look.
* That a law reaches `d` in `features` is Kiefer and Wolfowitz (1960), by name; `BamdpDesign.choose_list` does it up to a logarithm.
* Not new: change of measure, a random walk with drift, optimal design.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Spill
open FewDraws Climb Growth
universe u

/-! ### What another's life can teach -/

section Teach
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q q₀ : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (q₀ t)] [∀ t, IsMarkovKernel (π t)]

/-- Two worlds that are alike until something of `R` is done: any event of the life is as likely in both, up to the chance that `R` is done at all. -/
lemma apart {R : ∀ t, Set ((Θ × Past S A O t) × A)} (hR : ∀ t, MeasurableSet (R t)) (hq : ∀ t y, y.1 ∉ Loud R t → y ∉ R t → q t y = q₀ t y) (t : ℕ) {V : Set (Θ × Past S A O t)} (hV : MeasurableSet V) :
    life μ q π t V ≤ life μ q₀ π t V + life μ q₀ π t (Loud R t) := by
  have mL := loud_meas hR t
  have h1 := BodyKnown.hush (μ := μ) (π := π) hR hq t (f := V.indicator 1) (measurable_one.indicator hV)
  have h2 := BodyKnown.loud_same (μ := μ) (π := π) hR hq t
  have e : ∀ P : Measure (Θ × Past S A O t), ∫⁻ x, (Loud R t)ᶜ.indicator (V.indicator 1) x ∂P = P ((Loud R t)ᶜ ∩ V) := fun P => by
    rw [Set.indicator_indicator, lintegral_indicator_one (mL.compl.inter hV)]
  rw [e, e] at h1
  calc _ ≤ life μ q π t ((Loud R t)ᶜ ∩ V) + life μ q π t (Loud R t) := by
        refine (measure_mono fun x hx => ?_).trans (measure_union_le _ _)
        by_cases h : x ∈ Loud R t
        · exact Or.inr h
        · exact Or.inl ⟨h, hx⟩
    _ ≤ _ := by rw [h1, h2]; gcongr; exact Set.inter_subset_right

open Classical in
/-- How often `D` was done. -/
noncomputable def seen (D : ∀ t, Set ((Θ × Past S A O t) × A)) : ∀ t, Θ × Past S A O t → ℕ
  | 0, _ => 0
  | t + 1, x => seen D t (x.1, x.2.1) + if ((x.1, x.2.1), x.2.2.1) ∈ D t then 1 else 0

variable {D : ∀ t, Set ((Θ × Past S A O t) × A)}

lemma seen_meas (hD : ∀ t, MeasurableSet (D t)) : ∀ t, Measurable (seen D t)
  | 0 => measurable_const
  | t + 1 => ((seen_meas hD t).comp (by fun_prop : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1))).add
      (Measurable.ite ((hD t).preimage (by fun_prop : Measurable fun x : Θ × Past S A O (t + 1) => ((x.1, x.2.1), x.2.2.1))) measurable_const measurable_const)

lemma seen_mean (hD : ∀ t, MeasurableSet (D t)) (N : ℕ) : ∫⁻ x, (seen D N x : ℝ≥0∞) ∂life μ q π N = ∑ t ∈ Finset.range N, ∫⁻ x, π t x.2 {a | (x, a) ∈ D t} ∂life μ q π t := by
  induction N with
  | zero => simp [seen]
  | succ N ih =>
    have mc : ∀ t, Measurable fun x : Θ × Past S A O t => (seen D t x : ℝ≥0∞) := fun t => (measurable_from_top (f := fun n : ℕ => (n : ℝ≥0∞))).comp (seen_meas hD t)
    rw [lint_succ N (mc _), Finset.sum_range_succ, ← ih, ← lintegral_add_left (mc N)]
    refine lintegral_congr fun x => ?_
    have e : ∀ a o, (seen D (N + 1) (x.1, (x.2, (a, o))) : ℝ≥0∞) = seen D N x + {a | (x, a) ∈ D N}.indicator 1 a := fun a o => by
      rw [seen]; push_cast
      by_cases h : (x, a) ∈ D N
      · rw [Set.indicator_of_mem (show a ∈ {a | (x, a) ∈ D N} from h), ite_eq_left (show ((x.1, x.2), a) ∈ D N from h)]; simp
      · rw [Set.indicator_of_notMem (show a ∉ {a | (x, a) ∈ D N} from h), ite_eq_right (show ((x.1, x.2), a) ∉ D N from h)]
    simp only [e, lintegral_const, measure_univ, mul_one]
    rw [lintegral_add_left measurable_const, lintegral_indicator_one (show MeasurableSet {a | (x, a) ∈ D N} from (hD N).preimage measurable_prodMk_left)]; simp

open Classical in
/-- **Who teaches must go there.** `D` is what way `b` needs, its late part, say: the worlds `q` and `q₀` are alike until `D` has been done `n` times; in one it then works and in the other not. Let any learner, from what is lived by `π`, tell the one from the other with error at most `δ`. Then `π` itself did `D` at least `(1 - 2 δ) n` times in the mean. How it came there does not matter. -/
theorem must_go (hD : ∀ t, MeasurableSet (D t)) {n : ℕ} (hn : 0 < n) (hq : ∀ t y, seen D t y.1 + (if y ∈ D t then 1 else 0) < n → q t y = q₀ t y) {N : ℕ} {V : Set (Θ × Past S A O N)} (hV : MeasurableSet V) {δ : ℝ≥0∞}
    (yes : 1 ≤ life μ q π N V + δ) (no : life μ q₀ π N V ≤ δ) : n * (1 - 2 * δ) ≤ ∑ t ∈ Finset.range N, ∫⁻ x, π t x.2 {a | (x, a) ∈ D t} ∂life μ q₀ π t := by
  set R : ∀ t, Set ((Θ × Past S A O t) × A) := fun t => {y | n ≤ seen D t y.1 + if y ∈ D t then 1 else 0} with hRd
  have hR : ∀ t, MeasurableSet (R t) := fun t =>
    measurableSet_le measurable_const (((seen_meas hD t).comp measurable_fst).add (Measurable.ite (hD t) measurable_const measurable_const))
  have hL : ∀ t (x : Θ × Past S A O t), x ∈ Loud R t → n ≤ seen D t x := fun t => by
    induction t with
    | zero => exact fun x hx => absurd hx (Set.notMem_empty x)
    | succ t ih =>
      rintro x (h | h)
      · rw [seen]; exact (ih _ h).trans (Nat.le_add_right _ _)
      · exact h
  have h1 := apart (μ := μ) (q := q) (q₀ := q₀) (π := π) hR (fun t y _ h => hq t y (not_le.1 h)) N hV
  have h2 : (n : ℝ≥0∞) * life μ q₀ π N (Loud R N) ≤ ∫⁻ x, (seen D N x : ℝ≥0∞) ∂life μ q₀ π N := by
    refine le_trans ?_ (mul_meas_ge_le_lintegral ((measurable_from_top (f := fun n : ℕ => (n : ℝ≥0∞))).comp (seen_meas hD N)) n)
    gcongr
    exact fun x h => show (n : ℝ≥0∞) ≤ (seen D N x : ℝ≥0∞) from Nat.cast_le.2 (hL N x h)
  rw [← seen_mean hD]
  refine le_trans ?_ h2
  gcongr
  rw [tsub_le_iff_right]
  calc 1 ≤ life μ q π N V + δ := yes
    _ ≤ (δ + life μ q₀ π N (Loud R N)) + δ := by gcongr; exact h1.trans (by gcongr)
    _ = _ := by ring

/-- **What has to be kept up is not reached by others.** `L` is how far along the way `b` the body is. It gets on by at most one, and only by an act that `b` would do; any other act lets it slip by one or more, back to at most `h`, where the ways part. If `π` does such an act beyond `h` with a chance of at most `κ`, given all that was, then it is `j` steps beyond `h` with a chance of at most `(κ / (1 - κ)) ^ j`, at any time. -/
theorem slips {L : ∀ t, Θ × Past S A O t → ℕ} (mL : ∀ t, Measurable (L t)) {U : ∀ t, Set ((Θ × Past S A O t) × A)} (hU : ∀ t, MeasurableSet (U t)) {h : ℕ} {κ : ℝ} (hκ0 : 0 ≤ κ) (hκ : κ < 1)
    (start : ∀ x, L 0 x ≤ h) (up : ∀ t x a o, L (t + 1) (x.1, (x.2, (a, o))) ≤ L t x + 1) (slip : ∀ t x a o, (x, a) ∉ U t → L (t + 1) (x.1, (x.2, (a, o))) ≤ max h (L t x - 1))
    (rare : ∀ t x, h ≤ L t x → (π t x.2).real {a | (x, a) ∈ U t} ≤ κ) : ∀ t j : ℕ, (life μ q π t).real {x | h + j ≤ L t x} ≤ (κ / (1 - κ)) ^ j := by
  have k1 : 0 < 1 - κ := by linarith
  have r0 : 0 ≤ κ / (1 - κ) := by positivity
  intro t
  induction t with
  | zero =>
    intro j
    rcases j.eq_zero_or_pos with rfl | hj
    · have hP := life_prob (μ := μ) (q := q) (π := π) 0
      simp
    · have : {x : Θ × Past S A O 0 | h + j ≤ L 0 x} = ∅ := Set.eq_empty_of_forall_notMem fun x hx => by
        have := start x; have h' : h + j ≤ L 0 x := hx; omega
      rw [this, measureReal_empty]; positivity
  | succ t ih =>
    intro j
    have hP := life_prob (μ := μ) (q := q) (π := π) t
    have hP' := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    rcases j with _ | j
    · simp
    have mE : ∀ m, MeasurableSet {x | m ≤ L t x} := fun m => mL t (measurableSet_Ici (a := m))
    have mE' : MeasurableSet {x | h + (j + 1) ≤ L (t + 1) x} := mL (t + 1) (measurableSet_Ici (a := h + (j + 1)))
    set a₀ := (life μ q π t).real {x | h + j ≤ L t x} with ha₀
    set a₂ := (life μ q π t).real {x | h + (j + 2) ≤ L t x} with ha₂
    have h1 : (life μ q π (t + 1)).real {x | h + (j + 1) ≤ L (t + 1) x} ≤ κ * a₀ + (1 - κ) * a₂ := by
      have e0 : (life μ q π (t + 1)).real {x | h + (j + 1) ≤ L (t + 1) x} = ∫ x, {x | h + (j + 1) ≤ L (t + 1) x}.indicator (fun _ => (1:ℝ)) x ∂life μ q π (t + 1) := by
        rw [integral_indicator mE', setIntegral_const]; simp
      rw [e0, int_succ (measurable_const.indicator mE') (B := 1) fun x => by by_cases hx : x ∈ {x | h + (j + 1) ≤ L (t + 1) x} <;> simp [hx]]
      have i0 : Integrable ({x | h + j ≤ L t x}.indicator fun _ => κ) (life μ q π t) := (integrable_const _).indicator (mE _)
      have i2 : Integrable ({x | h + (j + 2) ≤ L t x}.indicator fun _ => 1 - κ) (life μ q π t) := (integrable_const _).indicator (mE _)
      have key : ∀ x, ∫ a, ∫ o, {x | h + (j + 1) ≤ L (t + 1) x}.indicator (fun _ => (1:ℝ)) (x.1, (x.2, (a, o))) ∂q t (x, a) ∂π t x.2 ≤ {x | h + j ≤ L t x}.indicator (fun _ => κ) x + {x | h + (j + 2) ≤ L t x}.indicator (fun _ => 1 - κ) x := fun x => by
        have mU : MeasurableSet {a | (x, a) ∈ U t} := (hU t).preimage measurable_prodMk_left
        by_cases h2 : h + (j + 2) ≤ L t x
        · rw [Set.indicator_of_mem (show x ∈ {x | h + j ≤ L t x} from by show h + j ≤ L t x; omega), Set.indicator_of_mem (show x ∈ {x | h + (j + 2) ≤ L t x} from h2), add_sub_cancel]
          have := leash_act (ν := π t x.2) (κ := (q t).comap (fun a : A => (x, a)) measurable_prodMk_left) (E := Set.univ) MeasurableSet.univ (f := fun _ _ => (1:ℝ)) (u := 1) (v := 0) zero_le_one le_rfl (fun _ _ _ => rfl) (fun a ha => absurd (Set.mem_univ a) ha)
          simp only [Kernel.comap_apply, probReal_univ, one_mul, add_zero] at this
          refine le_trans (integral_mono_of_nonneg (Filter.Eventually.of_forall fun a => integral_nonneg fun o => Set.indicator_nonneg (fun _ _ => zero_le_one) _) ?_ (Filter.Eventually.of_forall fun a => integral_mono_of_nonneg (Filter.Eventually.of_forall fun o => Set.indicator_nonneg (fun _ _ => zero_le_one) _) (integrable_const (1:ℝ)) (Filter.Eventually.of_forall fun o => Set.indicator_le_self' (fun _ _ => zero_le_one) _))) this
          simp
        · rw [Set.indicator_of_notMem (show x ∉ {x | h + (j + 2) ≤ L t x} from h2), add_zero]
          have off : ∀ a, (x, a) ∉ U t → ∀ o, ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)) ∉ {x | h + (j + 1) ≤ L (t + 1) x} := fun a ha o hc => by
            have h3 := slip t x a o ha
            have h4 : h + (j + 1) ≤ L (t + 1) (x.1, (x.2, (a, o))) := hc
            omega
          by_cases h0 : h + j ≤ L t x
          · rw [Set.indicator_of_mem (show x ∈ {x | h + j ≤ L t x} from h0)]
            have c : ∀ a, ∫ o, {x | h + (j + 1) ≤ L (t + 1) x}.indicator (fun _ => (1:ℝ)) (x.1, (x.2, (a, o))) ∂q t (x, a) ≤ {a | (x, a) ∈ U t}.indicator (fun _ => 1) a := fun a => by
              by_cases ha : (x, a) ∈ U t
              · rw [Set.indicator_of_mem (show a ∈ {a | (x, a) ∈ U t} from ha)]
                calc _ ≤ ∫ _, (1:ℝ) ∂q t (x, a) := integral_mono_of_nonneg (Filter.Eventually.of_forall fun o => Set.indicator_nonneg (fun _ _ => zero_le_one) _) (integrable_const _) (Filter.Eventually.of_forall fun o => Set.indicator_le_self' (fun _ _ => zero_le_one) _)
                  _ = 1 := by simp
              · rw [Set.indicator_of_notMem (show a ∉ {a | (x, a) ∈ U t} from ha)]
                simp only [Set.indicator_of_notMem (off a ha _), integral_zero, le_refl]
            calc _ ≤ ∫ a, {a | (x, a) ∈ U t}.indicator (fun _ => (1:ℝ)) a ∂π t x.2 := integral_mono_of_nonneg (Filter.Eventually.of_forall fun a => integral_nonneg fun o => Set.indicator_nonneg (fun _ _ => zero_le_one) _) ((integrable_const _).indicator mU) (Filter.Eventually.of_forall c)
              _ = (π t x.2).real {a | (x, a) ∈ U t} := by rw [integral_indicator mU, setIntegral_const]; simp
              _ ≤ κ := rare t x (by omega)
          · rw [Set.indicator_of_notMem (show x ∉ {x | h + j ≤ L t x} from h0)]
            have z : ∀ a o, ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)) ∉ {x | h + (j + 1) ≤ L (t + 1) x} := fun a o hc => by
              have h3 := up t x a o
              have h4 : h + (j + 1) ≤ L (t + 1) (x.1, (x.2, (a, o))) := hc
              omega
            simp only [Set.indicator_of_notMem (z _ _), integral_zero, le_refl]
      calc _ ≤ ∫ x, ({x | h + j ≤ L t x}.indicator (fun _ => κ) x + {x | h + (j + 2) ≤ L t x}.indicator (fun _ => 1 - κ) x) ∂life μ q π t :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => integral_nonneg fun a => integral_nonneg fun o => Set.indicator_nonneg (fun _ _ => zero_le_one) _) (i0.add i2) (Filter.Eventually.of_forall key)
        _ = _ := by rw [integral_add i0 i2, integral_indicator (mE _), integral_indicator (mE _), setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul]; ring
    calc _ ≤ κ * a₀ + (1 - κ) * a₂ := h1
      _ ≤ κ * (κ / (1 - κ)) ^ j + (1 - κ) * (κ / (1 - κ)) ^ (j + 2) := by gcongr; exacts [ih j, ih (j + 2)]
      _ = (κ / (1 - κ)) ^ j * (κ + (1 - κ) * (κ / (1 - κ)) ^ 2) := by rw [pow_add]; ring
      _ = _ := by
        have : κ + (1 - κ) * (κ / (1 - κ)) ^ 2 = κ / (1 - κ) := by field_simp; ring
        rw [this, pow_succ]

open Classical in
/-- **Then it isn't taught.** Let `D` lie `j` steps beyond where the ways part, and what is short of it slip back as in `slips`. Then a stream of `N` acts that goes on like `b` with chance at most `κ` can teach what needs `n` times `D` only if `(1 - 2 δ) n ≤ N (κ / (1 - κ)) ^ j`. -/
theorem closed {L : ∀ t, Θ × Past S A O t → ℕ} (mL : ∀ t, Measurable (L t)) {U : ∀ t, Set ((Θ × Past S A O t) × A)} (hU : ∀ t, MeasurableSet (U t)) {h : ℕ} {κ : ℝ} (hκ0 : 0 ≤ κ) (hκ : κ < 1)
    (start : ∀ x, L 0 x ≤ h) (up : ∀ t x a o, L (t + 1) (x.1, (x.2, (a, o))) ≤ L t x + 1) (slip : ∀ t x a o, (x, a) ∉ U t → L (t + 1) (x.1, (x.2, (a, o))) ≤ max h (L t x - 1))
    (rare : ∀ t x, h ≤ L t x → (π t x.2).real {a | (x, a) ∈ U t} ≤ κ) (hD : ∀ t, MeasurableSet (D t)) {j : ℕ} (far : ∀ t y, y ∈ D t → h + j ≤ L t y.1)
    {n : ℕ} (hn : 0 < n) (hq : ∀ t y, seen D t y.1 + (if y ∈ D t then 1 else 0) < n → q t y = q₀ t y) {N : ℕ} {V : Set (Θ × Past S A O N)} (hV : MeasurableSet V) {δ : ℝ≥0∞}
    (yes : 1 ≤ life μ q π N V + δ) (no : life μ q₀ π N V ≤ δ) : n * (1 - 2 * δ) ≤ N * ENNReal.ofReal ((κ / (1 - κ)) ^ j) := by
  refine (must_go hD hn hq hV yes no).trans ?_
  have h1 : ∀ t, ∫⁻ x, π t x.2 {a | (x, a) ∈ D t} ∂life μ q₀ π t ≤ ENNReal.ofReal ((κ / (1 - κ)) ^ j) := fun t => by
    have hP := life_prob (μ := μ) (q := q₀) (π := π) t
    have mE : MeasurableSet {x | h + j ≤ L t x} := mL t (measurableSet_Ici (a := h + j))
    calc _ ≤ ∫⁻ x, {x | h + j ≤ L t x}.indicator 1 x ∂life μ q₀ π t := lintegral_mono fun x => by
          by_cases hx : h + j ≤ L t x
          · rw [Set.indicator_of_mem (show x ∈ {x | h + j ≤ L t x} from hx)]; exact prob_le_one
          · have : {a | (x, a) ∈ D t} = ∅ := Set.eq_empty_of_forall_notMem fun a ha => hx (far t (x, a) ha)
            rw [this, measure_empty]; exact bot_le
      _ = ENNReal.ofReal ((life μ q₀ π t).real {x | h + j ≤ L t x}) := by rw [lintegral_indicator_one mE, ofReal_measureReal]
      _ ≤ _ := ENNReal.ofReal_le_ofReal (slips mL hU hκ0 hκ start up slip rare t j)
  calc _ ≤ ∑ _ ∈ Finset.range N, ENNReal.ofReal ((κ / (1 - κ)) ^ j) := Finset.sum_le_sum fun t _ => h1 t
    _ = _ := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

end Teach

/-! ### The stream that teaches all -/

section Design
variable {A B : Type*} [MeasurableSpace A] [MeasurableSpace B] {k : A → B → ℝ≥0∞}

/-- What the way that is taught least gets from an act, if acts are drawn from `ν`. `k a b` is what an act of `a` teaches `b`. -/
noncomputable def least (k : A → B → ℝ≥0∞) (ν : Measure A) : ℝ≥0∞ := ⨅ b, ∫⁻ a, k a b ∂ν

/-- **No stream does better than this.** If there is a law `ξ` of ways such that no act teaches them more than `C` in the mean, then no law of acts teaches every way more than `C`. With `m` ways, each taught only by its own acts, `C` is `1 / m`. -/
theorem no_better (mk : Measurable (Function.uncurry k)) (ν : Measure A) [IsProbabilityMeasure ν] (ξ : Measure B) [IsProbabilityMeasure ξ] {C : ℝ≥0∞} (h : ∀ a, ∫⁻ b, k a b ∂ξ ≤ C) : least k ν ≤ C := by
  calc least k ν = ∫⁻ _, least k ν ∂ξ := by simp
    _ ≤ ∫⁻ b, ∫⁻ a, k a b ∂ν ∂ξ := lintegral_mono fun b => iInf_le _ b
    _ = ∫⁻ a, ∫⁻ b, k a b ∂ξ ∂ν := (lintegral_lintegral_swap mk.aemeasurable).symm
    _ ≤ ∫⁻ _, C ∂ν := lintegral_mono h
    _ = C := by simp

/-- Drawing from `ν` teaches every way that is taught at least `σ` by a share `m` of what is drawn. -/
theorem drawn (mk : Measurable (Function.uncurry k)) (ν : Measure A) {σ m : ℝ≥0∞} (h : ∀ b, m ≤ ν {a | σ ≤ k a b}) : σ * m ≤ least k ν :=
  le_iInf fun b => (mul_le_mul_right (h b) σ).trans (mul_meas_ge_le_lintegral (mk.comp (measurable_id.prodMk measurable_const)) σ)

/-- **Living by the best way alone** teaches no more than what it teaches the way it teaches least; with the share `ε` of a stream that teaches all, every way gets at least `ε` of that. -/
theorem alone (mk : Measurable (Function.uncurry k)) (a : A) (b : B) (ν : Measure A) (ε : ℝ≥0∞) : least k (Measure.dirac a) ≤ k a b ∧ ε * least k ν ≤ least k ((1 - ε) • Measure.dirac a + ε • ν) := by
  constructor
  · refine (iInf_le _ b).trans_eq ?_
    have m1 : Measurable fun a => k a b := mk.comp (measurable_id.prodMk measurable_const)
    rw [lintegral_dirac' _ m1]
  · refine le_iInf fun b => ?_
    rw [lintegral_add_measure, lintegral_smul_measure, lintegral_smul_measure]
    exact le_add_left (mul_le_mul_right (iInf_le _ b) ε)

open Matrix in
/-- **With `d` features all counts by `d`, not by the number of ways.** If ways share by being linear in `d` features, `b` is known after `n` acts of the law `w` up to `φ b · M⁻¹ φ b / n`. In the mean over the acts themselves this is `d`, for every law; so some way that is lived is known no better, and `d` is the least that a law can reach for the worst one. -/
theorem features {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] (φ : ι → κ → ℝ) (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (h1 : ∑ i, w i = 1) (inv : IsUnit (∑ i, w i • vecMulVec (φ i) (φ i)).det) :
    ∑ i, w i * (φ i ⬝ᵥ (∑ i, w i • vecMulVec (φ i) (φ i))⁻¹ *ᵥ φ i) = Fintype.card κ ∧ ∃ i, (Fintype.card κ : ℝ) ≤ φ i ⬝ᵥ (∑ i, w i • vecMulVec (φ i) (φ i))⁻¹ *ᵥ φ i := by
  set M := ∑ i, w i • vecMulVec (φ i) (φ i) with hM
  have e : ∀ i, φ i ⬝ᵥ M⁻¹ *ᵥ φ i = (M⁻¹ * vecMulVec (φ i) (φ i)).trace := fun i => by
    rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm]
  have h2 : ∑ i, w i * (φ i ⬝ᵥ M⁻¹ *ᵥ φ i) = Fintype.card κ := by
    simp only [e]
    calc _ = (M⁻¹ * M).trace := by
          conv_rhs => rw [hM, Matrix.mul_sum, trace_sum]
          exact Finset.sum_congr rfl fun i _ => by rw [Matrix.mul_smul, trace_smul, smul_eq_mul, hM]
      _ = _ := by rw [nonsing_inv_mul _ inv, trace_one]
  refine ⟨h2, ?_⟩
  by_contra hc; push Not at hc
  obtain ⟨j, -, hj⟩ : ∃ j ∈ Finset.univ, 0 < w j := by
    by_contra h; push Not at h
    linarith [Finset.sum_nonpos h]
  have : ∑ i, w i * (φ i ⬝ᵥ M⁻¹ *ᵥ φ i) < ∑ i, w i * Fintype.card κ := Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (hc i).le (hw i)) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (hc j) hj⟩
  rw [h2, ← Finset.sum_mul, h1, one_mul] at this
  exact lt_irrefl _ this

end Design

/-! ### Breadth with spillover -/

section Shared
variable {Z : Type*}

/-- How far `x` has grown after `t` acts of the life `z`, own acts and others. -/
def grown (k : Z → Z → ℝ) (z : ℕ → Z) (t : ℕ) (x : Z) : ℝ := ∑ i ∈ Finset.range t, k (z i) x

/-- **All at once.** Every act teaches every way at least `σ`. After `B ≥ n / σ` acts of any kind every way has grown by `n`. Who then lives by the one that pays most earns at least what any way pays that has grown by `n`, in all acts left. The number of ways is not in it. -/
theorem all_at_once {k : Z → Z → ℝ} {σ : ℝ} (hσ : 0 ≤ σ) (hk : ∀ a b, σ ≤ k a b) {r : Z → ℝ → ℝ} (hr : ∀ x, Monotone (r x)) (h0 : ∀ x y, 0 ≤ r x y) {z : ℕ → Z} {B N : ℕ} (hB : B ≤ N) {n : ℝ} (hn : n ≤ σ * B)
    {c : Z} (best : ∀ x, r x (grown k z B x) ≤ r c (grown k z B c)) (live : ∀ t, B ≤ t → z t = c) (x : Z) : (N - B) * r x n ≤ ∑ t ∈ Finset.range N, r (z t) (grown k z t (z t)) := by
  have g1 : ∀ x, n ≤ grown k z B x := fun x => hn.trans (by
    calc σ * B = ∑ _ ∈ Finset.range B, σ := by simp [mul_comm]
      _ ≤ _ := Finset.sum_le_sum fun i _ => hk _ _)
  have g2 : ∀ t, B ≤ t → grown k z B c ≤ grown k z t c := fun t ht =>
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 ht) fun _ _ _ => hσ.trans (hk _ _)
  rw [← Finset.sum_range_add_sum_Ico _ hB]
  have h1 : (N - B) * r x n ≤ ∑ t ∈ Finset.Ico B N, r (z t) (grown k z t (z t)) := by
    calc _ = ∑ _ ∈ Finset.Ico B N, r x n := by simp [Nat.cast_sub hB]
      _ ≤ _ := Finset.sum_le_sum fun t ht => by
        have ht := (Finset.mem_Ico.1 ht).1
        rw [live t ht]
        exact (hr x (g1 x)).trans ((best x).trans (hr c (g2 t ht)))
  linarith [Finset.sum_nonneg (s := Finset.range B) (f := fun t => r (z t) (grown k z t (z t))) fun t _ => h0 _ _]

end Shared
end Spill
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Spill.must_go
#print axioms Bamdp.WholeLife.Spill.slips
#print axioms Bamdp.WholeLife.Spill.closed
#print axioms Bamdp.WholeLife.Spill.no_better
#print axioms Bamdp.WholeLife.Spill.drawn
#print axioms Bamdp.WholeLife.Spill.features
#print axioms Bamdp.WholeLife.Spill.alone
#print axioms Bamdp.WholeLife.Spill.all_at_once
