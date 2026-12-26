import BamdpOneLineMemory
import Mathlib.MeasureTheory.Constructions.Polish.EmbeddingReal

/-!
# A reading of `BamdpOneLineMemory`

**A state that isn't a record is set up rightly.** `lived` is the joint law of world and state under the agent's own rules, `cert` the least loss by any rule that reads the state. So what a state means takes in what else is written into it, and nothing is claimed that isn't so. `line_exists` chooses way and write for all states together, by that law: a program that knows the prior and the count `m`, both outside the state.

**From any start.** `steady`: on the line what isn't known never grows, `cert (m + 1) ≤ cert m + η m / (m + 1)`, from any start, if it may leave the state as it is. `no_worse` is about any writes at all, and there a blank start is needed (`informed`: from nothing open to half an episode open in one write).

**What `near` asks of a small state is the ask, not the write.** `hand_on`: a state that can hold ONE way gives nothing away in its write, in any body: it writes down how to live next. What may go wrong is that no single ask helps at the belief such a state leaves.

**There is a body with chance where three states meet the test** (`clue_helps`, `clue_near`): one bit, an ask shows it with the chance `q` and else gives a clue. The state drops every clue. `Helps` holds at every law of world and state, with `R = 2`, `r = 1 - q`, `b = 0`.

**Neither the blank start nor the log belongs to the proof** (`near_by`). What is open now needs no paying, since the agent's own way leaves as much open. With `F m` for the rest of the price: at most `2 / (1 - r) · (cert at the start + Σ F m / (m + 1) + Σ b m)`, from any start.

**`k` numbers bind nothing by themselves** (`one_real`): one real number can hold the whole record, for an episode and for the best agent from there on. The floor of `k_numbers` is one on the reading.

**`wiped` is no agent of the line** (`wiped_moves`): its memory can't leave the state as it is, so `twice` and `near` say nothing of it.

**Not in Lean.**
* The square case as a `Body`, by hand. World: the numbers. State: the held means. A way: a telling and an act; shown: the telling and its answer. Writes: the `hold` ones, `k` directions at most. A telling that hangs on the state does no better, as the doubt is convex in it. By `reached` the test of `near_by` is met with `F m = Phi (m + 1)`, `r = 0`, `b m` what lies open outside `S`, and by `Phi_shares` the bound is that of `held`, number for number. By `near` itself there is a log too much.
* Computed: directions all alike, 256 of them, all known well. To hold the `k` that turned out largest, and which they are, leaves 196, 132 and 35 open at `k` = 10, 30, 100, where `k` directions fixed beforehand leave 246, 226 and 156.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLineMemory
namespace Checks

section Any
universe v
variable {W U : Type*} {O S H H' : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace H] [MeasurableSpace H']
variable {B : Body W U O} {G : ℕ → Set (Rule (S × O) S)} {η : ℕ → ℝ≥0∞} {μ : Measure (W × S)} {act : ℕ → Rule S U} {wr : ℕ → Rule (S × O) S}

/-- **On the line what isn't known never grows**, from ANY start, but for `η`: so long as it may leave the state as it is. -/
theorem steady [IsProbabilityMeasure μ] (hk : ∀ m, keep ∈ G m) (h : Line B G η μ act wr) (m : ℕ) :
    cert B (lived B μ act wr (m + 1)) ≤ cert B (lived B μ act wr m) + ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * η m := by
  set y := cert B (lived B μ act wr m) with hy
  set y' := cert B (lived B μ act wr (m + 1)) with hy'
  set l := lacks B (lived B μ act wr m) (act m) with hl
  have M0 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by simp
  have M1 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ ⊤ := by simp
  rcases eq_or_ne y ⊤ with t | t
  · rw [t]; simp
  rcases eq_or_ne (η m) ⊤ with e | e
  · rw [e, ENNReal.mul_top (ENNReal.inv_ne_zero.2 M1)]; simp
  have a : ∀ u, l + (m + 1 : ℕ) * y' ≤ lacks B (lived B μ act wr m) u + ((m + 1 : ℕ) * y + η m) := fun u => by
    have := (h m).2 u keep (hk m); rwa [kept, add_assoc] at this
  have b := le_iInf a
  rw [← ENNReal.iInf_add] at b
  have lt : l ≠ ⊤ := ne_top_of_le_ne_top (ENNReal.add_ne_top.2 ⟨t, ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top M1 t, e⟩⟩) (le_self_add.trans b)
  have c := (ENNReal.add_le_add_iff_left lt).1 (a (act m))
  have d := mul_le_mul_right c ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
  rwa [mul_add, ← mul_assoc, ← mul_assoc, ENNReal.inv_mul_cancel M0 M1, one_mul, one_mul] at d

/-- A write that says the same whatever came leaves the prior on the world. -/
lemma forgets (ν : Measure (W × S)) [IsProbabilityMeasure ν] (u : Rule S U) (s : S) : left (told B ν u) ⟨fun _ => s, measurable_const⟩ = blank (ν.map Prod.fst) s := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  have m1 : Measurable fun w : W => F (w, s) := by fun_prop
  rw [lint_left _ _ hF, lint_told ν u (F := fun x : W × (S × O) => F (x.1, s)) (by fun_prop), blank, lintegral_map hF (by fun_prop), lintegral_map m1 measurable_fst]
  exact lintegral_congr fun x => by simp

/-- **`near` without a blank start and without its log.** What is open now need not be paid by the ask, as the agent's own way leaves as much open. So with `F m` for the rest of the price, the loss is at most `2 / (1 - r)` times the first doubt, `Σ F m / (m + 1)` and `Σ b m`. -/
theorem near_by [IsProbabilityMeasure μ] (hk : ∀ m, keep ∈ G m) (h : Line B G η μ act wr) {r : ℝ≥0} (hr : r < 1) {F b : ℕ → ℝ≥0∞} {N : ℕ}
    (hh : ∀ m < N, ∃ u, ∃ g ∈ G m, lacks B (lived B μ act wr m) u + (m + 1 : ℕ) * cert B (left (told B (lived B μ act wr m) u) g) ≤ cert B (lived B μ act wr m) + F m + (m + 1 : ℕ) * (r * cert B (lived B μ act wr m) + b m)) :
    loses B μ act wr N ≤ 2 * ((1 - r)⁻¹ : ℝ≥0) * (cert B μ + ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * F m + ∑ m ∈ range N, b m + ∑ m ∈ range N, η m) + ∑ m ∈ range N, η m := by
  set y := fun m => cert B (lived B μ act wr m) with hy
  have c0 : (2 * ((1 - r)⁻¹ : ℝ≥0) : ℝ≥0∞) ≠ 0 := by simp [(tsub_pos_of_lt hr).ne']
  rcases eq_or_ne (cert B μ) ⊤ with t | t
  · rw [t]; simp only [top_add, ENNReal.mul_top c0]; exact le_top
  rcases eq_or_ne (∑ m ∈ range N, η m) ⊤ with e | e
  · rw [e]; simp
  have ef : ∀ m < N, η m ≠ ⊤ := fun m hm => ne_top_of_le_ne_top e (single_le_sum (fun _ _ => zero_le) (mem_range.2 hm))
  have fin : ∀ m ≤ N, y m ≠ ⊤ := fun m => by
    induction m with
    | zero => exact fun _ => t
    | succ m ih => exact fun hm => ne_top_of_le_ne_top (ENNReal.add_ne_top.2 ⟨ih (by omega), ENNReal.mul_ne_top (by simp) (ef m (by omega))⟩) (steady hk h m)
  have step : ∀ m < N, y (m + 1) ≤ r * y m + (((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * F m + b m + η m) := fun m hm => by
    obtain ⟨u, g, hg, a⟩ := hh m hm
    have M0 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by simp
    have M1 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ ⊤ := by simp
    have c1 : (m + 1 : ℕ) * y (m + 1) ≤ F m + (m + 1 : ℕ) * (r * y m + b m) + (m + 1 : ℕ) * η m := by
      refine (ENNReal.add_le_add_iff_left (fin m hm.le)).1 ?_
      calc y m + (m + 1 : ℕ) * y (m + 1) ≤ lacks B (lived B μ act wr m) (act m) + (m + 1 : ℕ) * y (m + 1) := by gcongr; exact iInf_le _ _
        _ ≤ _ := (h m).2 u g hg
        _ ≤ (y m + F m + (m + 1 : ℕ) * (r * y m + b m)) + (m + 1 : ℕ) * η m := add_le_add a (le_mul_of_one_le_left' (by exact_mod_cast Nat.le_add_left 1 m))
        _ = _ := by ring
    have c2 := mul_le_mul_right c1 ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
    rw [← mul_assoc, ENNReal.inv_mul_cancel M0 M1, one_mul, mul_add, mul_add, ← mul_assoc _ _ (r * y m + b m), ← mul_assoc _ _ (η m), ENNReal.inv_mul_cancel M0 M1, one_mul, one_mul] at c2
    exact c2.trans (le_of_eq (by ring))
  have sum := falls (y := y) (b := fun m => ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * F m + b m + η m) hr N 0 fun j _ hj => step j (by omega)
  simp only [zero_add] at sum
  rw [sum_add_distrib, sum_add_distrib] at sum
  refine (twice hk h N).trans (add_le_add_left ?_ _)
  rw [mul_assoc]
  exact mul_le_mul_right (sum.trans (le_of_eq (by simp only [hy, lived]; ring))) _

/-- **A state that can hold one way gives nothing away in its write**: it writes down how to live next. So `share_free`'s second condition is always met there, with `ε = 0` and any `b m > 0`; what is left to ask of the body is the ask, at the belief that such a state leaves. -/
theorem hand_on (ν : Measure (W × S)) (u : Rule S U) (j : Rule U S) (i : Rule S U) (ij : ∀ x, i.1 (j.1 x) = x) {ε : ℝ≥0∞} (hε : 0 < ε) :
    ∃ g : Rule (S × O) S, cert B (left (told B ν u) g) ≤ cert B (told B ν u) + ε := by
  rcases eq_or_ne (cert B (told B ν u)) ⊤ with t | t
  · exact ⟨keep, by rw [t]; simp⟩
  · obtain ⟨c, hc⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t hε.ne')
    let g : Rule (S × O) S := ⟨fun x => j.1 (c.1 x), j.2.comp c.2⟩
    refine ⟨g, (iInf_le _ i).trans ?_⟩
    rw [lacks_left]
    have : i.after g = c := Subtype.ext (funext fun x => ij _)
    rw [this]; exact hc.le
end Any

/-! ### One real number may hold the whole record -/

section Number
variable {W U : Type*} {O : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] {B : Body W U O}

/-- **Why `k_numbers` must fix the reading beforehand.** Written into ONE real number, any record of numbers is all still there, for an episode and for the best agent from there on. -/
theorem one_real {H : Type} [MeasurableSpace H] [StandardBorelSpace H] [Nonempty H] (ν : Measure (W × H)) [IsProbabilityMeasure ν] :
    ∃ g : Rule H ℝ, cert B (left ν g) = cert B ν ∧ ∀ n, full B n (left ν g) = full B n ν := by
  obtain ⟨f, hf⟩ := exists_measurableEmbedding_real H
  let g : Rule H ℝ := ⟨f, hf.measurable⟩
  obtain ⟨r, hr, e⟩ := hf.exists_measurable_extend measurable_id fun _ => inferInstance
  have back : left (left ν g) ⟨r, hr⟩ = ν := by
    refine Measure.ext_of_lintegral _ fun F hF => ?_
    rw [lint_left _ _ hF, lint_left ν g (F := fun x : W × ℝ => F (x.1, r x.2)) (by fun_prop)]
    exact lintegral_congr fun x => by have := congrFun e x.2; simp only [Function.comp, id] at this; simp only [g, this]
  refine ⟨g, le_antisymm ?_ (cert_left ν g), fun n => le_antisymm ?_ (full_left n ν g)⟩
  · exact (cert_left (left ν g) ⟨r, hr⟩).trans (congrArg _ back).le
  · exact (full_left n (left ν g) ⟨r, hr⟩).trans (congrArg _ back).le
end Number

/-! ### A body with chance where a small state meets the test of `near` -/

section Clue
local instance : MeasurableSpace (Option Bool) := ⊤
local instance : DiscreteMeasurableSpace (Option Bool) := ⟨fun _ => trivial⟩

/-- One bit. To ask (`none`) loses 1; with the chance `q` it shows the bit, and else a clue that is right with the chance `β`. To guess loses 1 if wrong and shows nothing. -/
noncomputable def clue (q β : ℝ≥0) (hq : q ≤ 1) (hβ : β ≤ 1) : Body Bool (Option Bool) (Option Bool × Bool) where
  lack x := if x.2 = some x.1 then 0 else 1
  meas := Measurable.of_discrete
  see := Kernel.ofFunOfCountable fun x => if x.2 = none then (q : ℝ≥0∞) • Measure.dirac (some x.1, true) + ((1 - q : ℝ≥0) : ℝ≥0∞) • ((β : ℝ≥0∞) • Measure.dirac (none, x.1) + ((1 - β : ℝ≥0) : ℝ≥0∞) • Measure.dirac (none, !x.1)) else Measure.dirac (none, true)
  one := ⟨fun x => by
    show IsProbabilityMeasure (ite _ _ _)
    split_ifs
    · refine ⟨?_⟩
      simp only [add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one]
      have h1 : (β : ℝ≥0∞) + ((1 - β : ℝ≥0) : ℝ≥0∞) = 1 := by exact_mod_cast add_tsub_cancel_of_le hβ
      rw [h1, mul_one]; exact_mod_cast add_tsub_cancel_of_le hq
    · infer_instance⟩

variable {q β : ℝ≥0} {hq : q ≤ 1} {hβ : β ≤ 1}

lemma see_ask (w : Bool) (F : Option Bool × Bool → ℝ≥0∞) : ∫⁻ o, F o ∂(clue q β hq hβ).see (w, none) = q * F (some w, true) + ((1 - q : ℝ≥0) : ℝ≥0∞) * (β * F (none, w) + ((1 - β : ℝ≥0) : ℝ≥0∞) * F (none, !w)) := by
  have e : (clue q β hq hβ).see (w, none) = (q : ℝ≥0∞) • Measure.dirac (some w, true) + ((1 - q : ℝ≥0) : ℝ≥0∞) • ((β : ℝ≥0∞) • Measure.dirac (none, w) + ((1 - β : ℝ≥0) : ℝ≥0∞) • Measure.dirac (none, !w)) := by simp [clue, Kernel.ofFunOfCountable]
  rw [e]; simp only [lintegral_add_measure, lintegral_smul_measure, lintegral_dirac, smul_eq_mul]

lemma see_guess (w b : Bool) (F : Option Bool × Bool → ℝ≥0∞) : ∫⁻ o, F o ∂(clue q β hq hβ).see (w, some b) = F (none, true) := by
  have e : (clue q β hq hβ).see (w, some b) = Measure.dirac (none, true) := by simp [clue, Kernel.ofFunOfCountable]
  rw [e]; simp

/-- To ask, or to guess for `n` episodes. -/
noncomputable def way (n : ℕ) (x : Bool × Option Bool) : ℝ≥0∞ := if x.2 = none then 1 else if x.2 = some x.1 then 0 else n

variable {H : Type} [MeasurableSpace H]
noncomputable def wayed (n : ℕ) (ν : Measure (Bool × H)) (v : Rule H (Option Bool)) : ℝ≥0∞ := ∫⁻ x, way n (x.1, v.1 x.2) ∂ν

lemma way_m (n : ℕ) (v : Rule H (Option Bool)) : Measurable fun x : Bool × H => way n (x.1, v.1 x.2) := (Measurable.of_discrete (f := way n)).comp (measurable_fst.prodMk (v.2.comp measurable_snd))

/-- The best agent loses at least what the better of asking and guessing for good would, chosen by the record. -/
lemma full_ge : ∀ n {H : Type} [MeasurableSpace H] (ν : Measure (Bool × H)) [IsProbabilityMeasure ν], ⨅ v, wayed n ν v ≤ full (clue q β hq hβ) n ν
  | 0, _, _, ν, _ => (iInf_le _ ⟨fun _ => some true, measurable_const⟩).trans (by simp [wayed, way])
  | n + 1, H, _, ν, _ => by
    refine le_iInf fun u => ?_
    refine le_trans ?_ (add_le_add_right (full_ge n (told (clue q β hq hβ) ν u)) _)
    rw [ENNReal.add_iInf]
    refine le_iInf fun v => ?_
    let v' : H → Option Bool := fun h => v.1 (h, (none, true))
    have mv : Measurable v' := v.2.comp (by fun_prop)
    let pick (f : Option Bool × Option Bool → Option Bool) : Rule H (Option Bool) := ⟨fun h => f (u.1 h, v' h), (Measurable.of_discrete (f := f)).comp (u.2.prodMk mv)⟩
    let r1 := pick fun x => if x.1 = none ∨ x.2 = none then none else x.1
    let r2 := pick fun x => if x.1 = none ∨ x.2 = none then none else x.2
    set I := ⨅ v, wayed (n + 1) ν v
    have two : ((n + 1 : ℕ) : ℝ≥0∞) * I ≤ (n + 1 : ℕ) * (lacks (clue q β hq hβ) ν u + wayed n (told (clue q β hq hβ) ν u) v) := by
      calc ((n + 1 : ℕ) : ℝ≥0∞) * I = I + n * I := by push_cast; ring
        _ ≤ wayed (n + 1) ν r1 + n * wayed (n + 1) ν r2 := by gcongr <;> exact iInf_le _ _
        _ = ∫⁻ x, (way (n + 1) (x.1, r1.1 x.2) + n * way (n + 1) (x.1, r2.1 x.2)) ∂ν := by
            rw [lintegral_add_left (way_m _ _), lintegral_const_mul _ (way_m _ _)]; rfl
        _ ≤ ∫⁻ x, (n + 1 : ℕ) * ((clue q β hq hβ).lack (x.1, u.1 x.2) + ∫⁻ o, way n (x.1, v.1 (x.2, o)) ∂(clue q β hq hβ).see (x.1, u.1 x.2)) ∂ν := by
            refine lintegral_mono fun x => ?_
            obtain ⟨w, h⟩ := x
            simp only [r1, r2, pick]
            rcases hu : u.1 h with _ | b
            · simp only [true_or, ite_true, way, clue]
              simp only [reduceCtorEq, ite_false, mul_add, mul_one]
              refine le_trans (le_of_eq ?_) le_self_add
              push_cast; ring
            · rw [see_guess]
              rcases hv : v.1 (h, (none, true)) with _ | b'
              · simp only [v', hv, or_true, ite_true, way, mul_add, mul_one]
                refine le_trans (le_of_eq ?_) le_add_self
                push_cast; ring
              · simp only [v', hv, way, clue]
                refine le_of_eq ?_
                by_cases h1 : b = w <;> by_cases h2 : b' = w <;> simp [h1, h2] <;> ring
        _ = _ := by
            have m1 : Measurable fun x : Bool × H => (clue q β hq hβ).lack (x.1, u.1 x.2) := (clue q β hq hβ).meas.comp (way_meas u)
            rw [wayed, lint_told ν u (way_m n v), lintegral_const_mul' _ _ (by simp), lintegral_add_left m1]; rfl
    exact (ENNReal.mul_le_mul_iff_right (by simp) (by simp)).1 two

/-- **The test of `near`, met by three states at EVERY law of world and state**, so whatever the agent did: `R = 2`, `r = 1 - q`, nothing given away. The state drops every clue. -/
theorem clue_helps {G : ℕ → Set (Rule (Option Bool × (Option Bool × Bool)) (Option Bool))} (hG : ∀ m, G m = Set.univ) (ν : ℕ → Measure (Bool × Option Bool)) [∀ m, IsProbabilityMeasure (ν m)] (m : ℕ) :
    Helps (clue q β hq hβ) G 2 (1 - q) (fun _ => 0) ν m := by
  have fin : Finite (Rule (Option Bool) (Option Bool)) := Subtype.finite
  have ne : Nonempty (Rule (Option Bool) (Option Bool)) := ⟨⟨id, measurable_id⟩⟩
  obtain ⟨v, hv⟩ := exists_eq_ciInf_of_finite (f := wayed (m + 1) (ν m))
  obtain ⟨c, hc⟩ := exists_eq_ciInf_of_finite (f := lacks (clue q β hq hβ) (ν m))
  let g : Rule (Option Bool × (Option Bool × Bool)) (Option Bool) := ⟨fun x => if x.2.1 = none then (if v.1 x.1 = none then c.1 x.1 else v.1 x.1) else x.2.1, Measurable.of_discrete⟩
  refine ⟨v, g, by rw [hG]; trivial, ?_⟩
  have low : wayed (m + 1) (ν m) v ≤ full (clue q β hq hβ) (m + 1) (ν m) := hv.le.trans (full_ge (m + 1) (ν m))
  have b1 : cert (clue q β hq hβ) (left (told (clue q β hq hβ) (ν m) v) g) ≤ ∫⁻ x, ∫⁻ o, (clue q β hq hβ).lack (x.1, g.1 (x.2, o)) ∂(clue q β hq hβ).see (x.1, v.1 x.2) ∂ν m := by
    refine (iInf_le _ ⟨id, measurable_id⟩).trans (le_of_eq ?_)
    rw [lacks_left, lacks, lint_told _ _ Measurable.of_discrete]; rfl
  have hc' : lacks (clue q β hq hβ) (ν m) c = cert (clue q β hq hβ) (ν m) := hc
  have hβ1 : (β : ℝ≥0∞) + ((1 - β : ℝ≥0) : ℝ≥0∞) = 1 := by exact_mod_cast add_tsub_cancel_of_le hβ
  calc _ ≤ lacks (clue q β hq hβ) (ν m) v + (m + 1 : ℕ) * ∫⁻ x, ∫⁻ o, (clue q β hq hβ).lack (x.1, g.1 (x.2, o)) ∂(clue q β hq hβ).see (x.1, v.1 x.2) ∂ν m := by gcongr
    _ = ∫⁻ x, ((clue q β hq hβ).lack (x.1, v.1 x.2) + (m + 1 : ℕ) * ∫⁻ o, (clue q β hq hβ).lack (x.1, g.1 (x.2, o)) ∂(clue q β hq hβ).see (x.1, v.1 x.2)) ∂ν m := by
        rw [lintegral_add_left Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete]; rfl
    _ ≤ ∫⁻ x, (2 * way (m + 1) (x.1, v.1 x.2) + (m + 1 : ℕ) * (((1 - q : ℝ≥0) : ℝ≥0∞) * (clue q β hq hβ).lack (x.1, c.1 x.2))) ∂ν m := by
        refine lintegral_mono fun x => ?_
        obtain ⟨w, s⟩ := x
        rcases hs : v.1 s with _ | b
        · simp only [see_ask]
          have e0 : (clue q β hq hβ).lack (w, g.1 (s, (some w, true))) = 0 := by simp [clue, g]
          have e1 : ∀ z, (clue q β hq hβ).lack (w, g.1 (s, (none, z))) = (clue q β hq hβ).lack (w, c.1 s) := fun z => by simp [g, hs]
          simp only [e0, e1]
          rw [← add_mul, hβ1, one_mul, mul_zero, zero_add]
          gcongr
          have : (clue q β hq hβ).lack (w, none) = 1 := by simp [clue]
          rw [this, way]; simp
        · simp only [see_guess]
          have e1 : (clue q β hq hβ).lack (w, g.1 (s, (none, true))) = (clue q β hq hβ).lack (w, some b) := by simp [g, hs]
          rw [e1]
          refine le_trans ?_ le_self_add
          by_cases h1 : b = w
          · simp [clue, h1]
          · have : (clue q β hq hβ).lack (w, some b) = 1 := by simp [clue, h1]
            rw [this, way]; simp only [reduceCtorEq, ite_false, Option.some.injEq, h1, mul_one, two_mul]
            gcongr; exact_mod_cast Nat.le_add_left 1 m
    _ = 2 * wayed (m + 1) (ν m) v + (m + 1 : ℕ) * (((1 - q : ℝ≥0) : ℝ≥0∞) * cert (clue q β hq hβ) (ν m)) := by
        rw [lintegral_add_left Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete, ← hc']; rfl
    _ ≤ _ := by rw [add_zero]; push_cast; gcongr

/-- So the line on three states is within a log of any agent with the whole record. -/
theorem clue_near (q0 : 0 < q) {π : Measure Bool} [IsProbabilityMeasure π] {η : ℕ → ℝ≥0∞} {act : ℕ → Rule (Option Bool) (Option Bool)} {wr : ℕ → Rule (Option Bool × (Option Bool × Bool)) (Option Bool)}
    (h : Line (clue q β hq hβ) (fun _ => Set.univ) η (blank π none) act wr) {N : ℕ} (hN : 0 < N) :
    loses (clue q β hq hβ) (blank π none) act wr N ≤ 2 * ((1 - (1 - q))⁻¹ : ℝ≥0) * ((1 + (2 : ℝ≥0) * ENNReal.ofReal (1 + Real.log N)) * full (clue q β hq hβ) N (blank π (none : Option Bool)) + ∑ _m ∈ range N, 0 + ∑ m ∈ range N, η m) + ∑ m ∈ range N, η m := by
  have mp : IsProbabilityMeasure (blank π (none : Option Bool)) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  exact near rfl (fun _ => trivial) h (tsub_lt_self one_pos q0) hN fun m _ => clue_helps (fun _ => rfl) _ m

/-- **`no_worse` needs the blank start.** The state holds the bit, and one write that forgets leaves half an episode open, where nothing was. -/
theorem informed (act : ℕ → Rule (Option Bool) (Option Bool)) : ∃ (μ : Measure (Bool × Option Bool)) (wr : ℕ → Rule (Option Bool × (Option Bool × Bool)) (Option Bool)), IsProbabilityMeasure μ ∧ cert (clue q β hq hβ) μ = 0 ∧ 2⁻¹ ≤ cert (clue q β hq hβ) (lived (clue q β hq hβ) μ act wr 1) := by
  let μ : Measure (Bool × Option Bool) := even.map fun w => (w, some w)
  have mp : IsProbabilityMeasure μ := (Measure.isProbabilityMeasure_map_iff (Measurable.of_discrete.aemeasurable)).2 inferInstance
  refine ⟨μ, fun _ => ⟨fun _ => none, measurable_const⟩, mp, ?_, ?_⟩
  · refine le_antisymm ((iInf_le _ ⟨id, measurable_id⟩).trans ?_) zero_le
    rw [lacks, lintegral_map Measurable.of_discrete Measurable.of_discrete]; simp [clue]
  · have : μ.map Prod.fst = even := by rw [Measure.map_map measurable_fst Measurable.of_discrete]; exact Measure.map_id
    rw [lived, lived, forgets, this]
    refine le_iInf fun u => ?_
    rw [lacks, blank, lintegral_map Measurable.of_discrete (by fun_prop), even]
    rcases h : u.1 none with _ | _ | _ <;> simp [clue, h, ENNReal.inv_two_add_inv_two]

/-- The memory of `wiped` can't leave its state as it is: `twice` and `near` don't speak of it. -/
theorem wiped_moves (wr : Rule (Option Bool × (Bool × Bool)) (Option Bool)) (hw : ∀ s x, wr.1 (s, (x, true)) = none) : wr ≠ keep := fun h => by
  have := hw (some true) true; rw [h] at this; exact Option.some_ne_none _ this
end Clue
end Checks
end OneLineMemory
end Bamdp

#print axioms Bamdp.OneLineMemory.Checks.steady
#print axioms Bamdp.OneLineMemory.Checks.near_by
#print axioms Bamdp.OneLineMemory.Checks.hand_on
#print axioms Bamdp.OneLineMemory.Checks.one_real
#print axioms Bamdp.OneLineMemory.Checks.clue_helps
#print axioms Bamdp.OneLineMemory.Checks.clue_near
#print axioms Bamdp.OneLineMemory.Checks.informed
#print axioms Bamdp.OneLineMemory.Checks.wiped_moves
