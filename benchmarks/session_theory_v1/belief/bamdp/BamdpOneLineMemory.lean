import BamdpCornersByDirection

/-!
# One line for ways and writes: a small memory, and what it costs to forget

**In short.** The agent holds a state, not the record. After `m` episodes it takes the way and the write together with the least of `loss now + (m + 1) · E[what isn't known, given the state held next]`. A write that forgets comes in at its own price, `(m + 1)` times what it raises that by; no rule says what to forget. Three findings.
1. Its loss is still at most twice what it doesn't know, summed over its life. The states need not be a growing record; it is enough that it may leave the state as it is.
2. Beside the best agent with the whole record, what is given away is added once, over the share an ask takes off. To give away a share of what ISN'T known is free if small enough. A memory that goes blank with a fixed chance each episode costs a factor of the order of `N`.
3. With independent directions, a square top and `k` held: within `8` of the floor for `k` numbers that are read along `k` directions fixed beforehand, without a log. `k` is enough, up to `8`, where nothing outside `k` directions is worth asking for in the whole life; where all are alike no memory read so does.

**The bodies of 1 and 2** (`Body`). Any world, ways, and things shown in an episode; `lack w u ≥ 0` is what `u` loses in the world `w` beside its best way. That holds the bodies of `BamdpOneLine` in kind (world: the hidden numbers; shown: course and answers); the translation isn't written out. The agent's own draws are part of what is shown. `cert` is the least loss by any rule that reads the state, so it is honest by definition. `full n` is the best agent that begins at a state and holds all of the record from there on.

* `twice`: loss `≤ 2 Σ cert(state)`, and `η` for lines met only nearly. `line_exists`: for any `η > 0` there is such an agent.
* `no_worse`: this stands in for "the best agent's loss doesn't grow along a life", which can fail once it forgets. (What isn't known in an episode never grows on the line, from any start: `steady` in `review/untilwrong/UntilWrongOneLineMemory.lean`.) From a blank start no state is worse than the start, whatever was forgotten. The start is all that is needed. (What is known at the start must count as the prior, not as part of what may be lost. The agent's program knows the prior and the count `m`; neither is counted in the state.)
* `near`: if at each of its states some way and write bring the line to `R` times the best agent's loss from there, the part `r < 1` of now, and `b m` given away, then its loss is at most `2/(1 - r) · ((1 + R (1 + log N)) · V + Σ b m)`, `V` the best with the whole record. So `b m = c V / (m + 1)` costs a log, no power of `N`.
* `share_free`: a write that gives away the part `ε` of what still isn't known is `Helps` with `(1 + ε) r`.
* `faded`: if the state is blank with a chance `ε m` in every world, any agent on it loses at least `Σ ε m` times what isn't known at the start. A fixed chance gives `N`, `c / (m + 1)` gives `c log N`. Such a memory can't leave its state as it is, so `near` doesn't speak of it. That `Σ b m` can be the true rate is shown by 3: `held` against `k_numbers`.
* `wiped`: one bit, a memory wiped with the chance `ε` each episode: at least `ε (N + 1) / 2`, whatever is done, where the best loses 1.

**3. The square top** (`square`): an act `x` pays `Σ d i (2 x i y i - (x i) ^ 2)`. Independent normal beliefs, `p i` known at first, a telling of `t i` costs `a i t i`. What isn't known is then `Σ d i / q i` and doesn't hang on the answers (`square_cert`). The memory holds the means of at most `k` directions; the rest go back to the prior (`hold`). `Phi N = Σ min_x (a i (x - p i) + N d i / x)`.
* `held`: loss `≤ 2 · (first morning) + 4 Phi N + 2 N · (what lies open outside S)`, for EVERY set `S` of `k` directions. It is told neither `N` nor `S`. `held_exists`: there is such an agent.
* `whole_floor`: any agent with the whole record, asking by its answers as it likes, loses `Phi N` at least; `lump`: and one loses `Phi N` and the first morning. `beside_any`: so the line loses at most `6 V + 2 N · (open outside S)`.
* `k_numbers`: any `k` numbers, however written and whatever the agent did, read along `k` directions fixed beforehand, leave open in an episode at least what lies outside some `k` directions. With the spread of the held mean for `v`, the same is the least one write to `k` numbers gives away: the tail of the weighted spread. Without a fixed reading there is no floor: one real number can hold the whole record. Nor does it bind a memory that picks what to hold by the answers and holds which. `for_its_size`: the line is within `8` of the greater of the two floors.
* `few_enough`: if `N d i ≤ a i (p i) ^ 2` outside `k` directions, at most `8 V`. With prior variances falling as `1 / i ^ α`, `a = d = 1`, that is `k` about `N ^ (1 / (2 α))`.
* `all_alike`: `n` like directions: `n - k` open in each episode, so `N (n - k)`, where the best loses at most `n (1 + 2 √N)`.

**Sizes** (worked out, not proved; `n = 256`, `N = 10⁴`, `a = d = 1`). Loss over the best agent's, the best holding the whole record:

| prior variances | worth asking for | `k = 1` | 3 | 10 | 30 | 100 | 256 |
|---|---|---|---|---|---|---|---|
| `1 / i²` | 9 | 2.65 | 1.45 | 1.24 | 1.24 | 1.24 | 1.24 |
| `1 / i` | 99 | 2.12 | 1.80 | 1.43 | 1.21 | 1.20 | 1.20 |
| all alike | 256 | 50 | 49 | 48 | 44 | 31 | 1.49 |

Over the greater of the two floors it was never above 1.51, there or with 20 draws of uneven prices (`n = 64`). There it did drop directions for dearer ones that had come to be worth asking for, 2 to 5 in a life, and asked again for none.

## What it does not say

* **In 1 and 2 the line is chosen for all states together.** What a state tells hangs on what else is written into it, and so on the agent's own law over states. It can't be read off one state by itself, and how to know it isn't treated. In 3 this trouble is away, since nothing hangs on the answers.
* **In 3 the exact belief is small too**: `n` means, and what is known runs by the clock. So what is saved is `n` numbers down to `k`, not `n²`. Which directions are held and how well is part of the program, not of the `k` numbers. Keys across the directions, where the doubt needs a matrix, aren't here; neither is a KDA store with its keys in the memory: `k` keys and `k` numbers could hold a whole mean, and `k_numbers` doesn't bind it.
* **To put back the prior is honest here because no ask hangs on an answer.** By hand: if asks do, what is left after erasing one direction, or after adding noise to a held mean, isn't normal given the state, and claiming the prior's spread may be wrong. So 3 doesn't carry over to corners.
* That `Helps` holds with a small memory at corners or in the bodies of `BamdpOneLine` isn't shown. It does hold in a body with one bit and clues, with three states (`clue_helps` in the reading). A state that can hold one way gives nothing away in its write; what is open is whether one ask helps at the belief such a state leaves. For the exact belief it holds at corners with `R` a log squared (`BamdpOneLineCorners.helps`). The one body here where the like is proved is that of 3 (`reached`: `R = 1`, `r = 0`, `b m` what lies open outside `S`), written there by itself and not as a `Body`. It can fail for every small `R`: a state that can't hold a way leaves `cert` above a floor, and `b m` is then a fixed amount.
* That the log in `near` is needed; that `8` is the least. Moves are known. How to find the choice isn't treated.

**Not new in kind**, from memory and not looked up: the state as a statistic judged by the loss it leaves, and garbling (Blackwell); principal components for `k_numbers`; approximate information states. The write priced by the episodes done, in one line with the way, I haven't seen put so; I haven't searched.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLineMemory

/-! ## Any body, any memory -/

section Any
universe v
variable {W U : Type*} {O S H H' : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace H] [MeasurableSpace H']

/-- A rule that can be measured. -/
abbrev Rule (A B : Type*) [MeasurableSpace A] [MeasurableSpace B] := {g : A → B // Measurable g}

/-- **A body in episodes.** In the world `w` the way `u` loses `lack w u` in the mean, beside the best way of `w`, and shows something with the chances `see (w, u)`. What is shown may hold a draw of the agent's own. -/
structure Body (W U : Type*) (O : Type v) [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] where
  lack : W × U → ℝ≥0∞
  meas : Measurable lack
  see : Kernel (W × U) O
  one : IsMarkovKernel see

variable (B : Body W U O)
instance : IsMarkovKernel B.see := B.one

/-- `μ` is the law of the world and the state together. What an episode loses in the mean, the way chosen by the state. -/
noncomputable def lacks (μ : Measure (W × S)) (u : Rule S U) : ℝ≥0∞ := ∫⁻ x, B.lack (x.1, u.1 x.2) ∂μ

/-- **What isn't known, given the state**: the least an episode can lose in the mean, if the way is chosen by the state. Honest by its definition: the state counts for what it tells, not for what it claims. -/
noncomputable def cert (μ : Measure (W × S)) : ℝ≥0∞ := ⨅ u, lacks B μ u

lemma way_meas (u : Rule S U) : Measurable fun x : W × S => (x.1, u.1 x.2) := measurable_fst.prodMk (u.2.comp measurable_snd)

/-- The world, and the state with what the episode showed. -/
noncomputable def told (μ : Measure (W × S)) (u : Rule S U) : Measure (W × (S × O)) := (μ ⊗ₘ B.see.comap _ (way_meas u)).map fun q => (q.1.1, (q.1.2, q.2))

/-- What is left of a record. -/
noncomputable def left (μ : Measure (W × H)) (g : Rule H H') : Measure (W × H') := μ.map fun x => (x.1, g.1 x.2)

/-- What the best agent with the whole record loses in `n` episodes. -/
noncomputable def full : ∀ (_ : ℕ) {H : Type v} [MeasurableSpace H], Measure (W × H) → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, _, _, μ => ⨅ u, lacks B μ u + full n (told B μ u)

instance (μ : Measure (W × S)) [IsProbabilityMeasure μ] (u : Rule S U) : IsProbabilityMeasure (told B μ u) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
lemma left_meas (g : Rule H H') : Measurable fun x : W × H => (x.1, g.1 x.2) := measurable_fst.prodMk (g.2.comp measurable_snd)
instance (μ : Measure (W × H)) [IsProbabilityMeasure μ] (g : Rule H H') : IsProbabilityMeasure (left μ g) := (Measure.isProbabilityMeasure_map_iff (left_meas g).aemeasurable).2 ‹_›

variable {B}

lemma lint_told (μ : Measure (W × S)) [IsProbabilityMeasure μ] (u : Rule S U) {F : W × (S × O) → ℝ≥0∞} (hF : Measurable F) : ∫⁻ x, F x ∂told B μ u = ∫⁻ x, ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) ∂μ := by
  rw [told, lintegral_map hF (by fun_prop), Measure.lintegral_compProd (by fun_prop)]; rfl

lemma lint_left (μ : Measure (W × H)) (g : Rule H H') {F : W × H' → ℝ≥0∞} (hF : Measurable F) : ∫⁻ x, F x ∂left μ g = ∫⁻ x, F (x.1, g.1 x.2) ∂μ := lintegral_map hF (left_meas g)

def Rule.after (u : Rule H' U) (g : Rule H H') : Rule H U := ⟨u.1 ∘ g.1, u.2.comp g.2⟩

lemma lacks_left (μ : Measure (W × H)) (g : Rule H H') (u : Rule H' U) : lacks B (left μ g) u = lacks B μ (u.after g) := lintegral_map (B.meas.comp (way_meas u)) (left_meas g)

/-- To know less of a record is to know less. -/
lemma cert_left (μ : Measure (W × H)) (g : Rule H H') : cert B μ ≤ cert B (left μ g) := le_iInf fun u => (iInf_le _ (u.after g)).trans (lacks_left μ g u).ge

lemma told_left (μ : Measure (W × H)) [IsProbabilityMeasure μ] (g : Rule H H') (u : Rule H' U) :
    told B (left μ g) u = left (told B μ (u.after g)) ⟨Prod.map g.1 id, g.2.prodMap measurable_id⟩ := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  have m : Measurable fun x : W × H' => ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) :=
    Measurable.lintegral_kernel_prod_right' (κ := B.see.comap _ (way_meas u)) (f := fun q : (W × H') × O => F (q.1.1, (q.1.2, q.2))) (by fun_prop)
  rw [lint_told _ _ hF, lint_left _ _ m, lint_left _ _ hF]
  exact (lint_told μ (u.after g) (F := fun x : W × (H × O) => F (x.1, (g.1 x.2.1, x.2.2))) (by have := g.2; fun_prop)).symm

/-- **Nor does it help the best agent to begin with less of a record.** -/
lemma full_left : ∀ n {H H' : Type v} [MeasurableSpace H] [MeasurableSpace H'] (μ : Measure (W × H)) [IsProbabilityMeasure μ] (g : Rule H H'), full B n μ ≤ full B n (left μ g)
  | 0, _, _, _, _, _, _, _ => le_rfl
  | n + 1, _, _, _, _, μ, _, g => le_iInf fun u => (iInf_le _ (u.after g)).trans (by
      rw [lacks_left, told_left]; gcongr; exact full_left n _ _)

lemma full_mono : ∀ n {H : Type v} [MeasurableSpace H] (μ : Measure (W × H)), full B n μ ≤ full B (n + 1) μ
  | 0, _, _, _ => zero_le
  | n + 1, _, _, μ => iInf_mono fun u => by gcongr; exact full_mono n _

lemma cert_full (μ : Measure (W × H)) : cert B μ ≤ full B 1 μ := iInf_mono fun _ => le_self_add

/-- The state after `m` episodes, with the world. `act m` is the way by the state, `wr m` the state next, by the state and what was shown. -/
noncomputable def lived (B : Body W U O) (μ : Measure (W × S)) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) : ℕ → Measure (W × S)
  | 0 => μ
  | m + 1 => left (told B (lived B μ act wr m) (act m)) (wr m)

/-- What the agent loses in `N` episodes, in the mean. -/
noncomputable def loses (B : Body W U O) (μ : Measure (W × S)) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (N : ℕ) : ℝ≥0∞ := ∑ m ∈ range N, lacks B (lived B μ act wr m) (act m)

/-- **One line for ways and writes.** After `m` episodes, the way and the write, out of the writes `G m` it may make, with the least of `loss now + (m + 1) · (what isn't known given the state held next)`, up to `η m`. Both are rules, chosen for all states together: what a state tells hangs on whatever else is written into it. -/
def Line (B : Body W U O) (G : ℕ → Set (Rule (S × O) S)) (η : ℕ → ℝ≥0∞) (μ : Measure (W × S)) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) : Prop :=
  ∀ m, wr m ∈ G m ∧ ∀ u, ∀ g ∈ G m, lacks B (lived B μ act wr m) (act m) + (m + 1 : ℕ) * cert B (lived B μ act wr (m + 1)) ≤ lacks B (lived B μ act wr m) u + (m + 1 : ℕ) * cert B (left (told B (lived B μ act wr m) u) g) + η m

/-- To leave the state as it is. -/
def keep : Rule (S × O) S := ⟨Prod.fst, measurable_fst⟩

lemma kept (μ : Measure (W × S)) [IsProbabilityMeasure μ] (u : Rule S U) : left (told B μ u) keep = μ := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  rw [lint_left _ _ hF, lint_told μ u (F := fun x : W × (S × O) => F (x.1, keep.1 x.2)) (hF.comp (left_meas keep))]
  exact lintegral_congr fun x => by simp [keep]

variable {G : ℕ → Set (Rule (S × O) S)} {η : ℕ → ℝ≥0∞} {μ : Measure (W × S)} {act : ℕ → Rule S U} {wr : ℕ → Rule (S × O) S}

instance lived_one [IsProbabilityMeasure μ] (m : ℕ) : IsProbabilityMeasure (lived B μ act wr m) := by
  induction m with
  | zero => rw [lived]; infer_instance
  | succ m ih => rw [lived]; infer_instance

/-- **1. Ways and writes are paid by not knowing.** All that is asked of the writes is that it may leave the state as it is. That the states are no growing record doesn't matter. -/
theorem twice [IsProbabilityMeasure μ] (hk : ∀ m, keep ∈ G m) (h : Line B G η μ act wr) (N : ℕ) :
    loses B μ act wr N ≤ 2 * ∑ m ∈ range N, cert B (lived B μ act wr m) + ∑ m ∈ range N, η m := by
  have : ∀ N : ℕ, loses B μ act wr N + N * cert B (lived B μ act wr N) ≤ 2 * ∑ m ∈ range N, cert B (lived B μ act wr m) + ∑ m ∈ range N, η m := by
    intro N
    induction N with
    | zero => simp [loses]
    | succ N ih =>
      set y := fun m => cert B (lived B μ act wr m) with hy
      have s : lacks B (lived B μ act wr N) (act N) + (N + 1 : ℕ) * y (N + 1) ≤ y N + (N + 1 : ℕ) * y N + η N := by
        have : ∀ u, lacks B (lived B μ act wr N) (act N) + (N + 1 : ℕ) * y (N + 1) ≤ lacks B (lived B μ act wr N) u + ((N + 1 : ℕ) * y N + η N) := fun u => by
          have := (h N).2 u keep (hk N); rwa [kept, add_assoc] at this
        have := le_iInf this
        rw [← ENNReal.iInf_add, ← add_assoc] at this
        exact this
      rw [loses, sum_range_succ, sum_range_succ, sum_range_succ, add_assoc]
      calc loses B μ act wr N + (lacks B (lived B μ act wr N) (act N) + (N + 1 : ℕ) * y (N + 1)) ≤ loses B μ act wr N + (y N + (N + 1 : ℕ) * y N + η N) := by gcongr
        _ = (loses B μ act wr N + N * y N) + (2 * y N + η N) := by push_cast; ring
        _ ≤ (2 * ∑ m ∈ range N, y m + ∑ m ∈ range N, η m) + (2 * y N + η N) := by gcongr
        _ = _ := by ring
  exact le_self_add.trans (this N)

/-- There is such an agent, for whatever writes it may make, up to any `η m > 0`. -/
theorem line_exists (hG : ∀ m, (G m).Nonempty) (hη : ∀ m, 0 < η m) [Nonempty (Rule S U)] : ∃ act wr, Line B G η μ act wr := by
  have pick : ∀ m (ν : Measure (W × S)), ∃ x : Rule S U × Rule (S × O) S, x.2 ∈ G m ∧ ∀ u, ∀ g ∈ G m, lacks B ν x.1 + (m + 1 : ℕ) * cert B (left (told B ν x.1) x.2) ≤ lacks B ν u + (m + 1 : ℕ) * cert B (left (told B ν u) g) + η m := fun m ν => by
    set c : Rule S U × G m → ℝ≥0∞ := fun x => lacks B ν x.1 + (m + 1 : ℕ) * cert B (left (told B ν x.1) (x.2 : Rule (S × O) S)) with hc
    have : Nonempty (G m) := (hG m).to_subtype
    rcases eq_or_ne (⨅ x, c x) ⊤ with t | t
    · obtain ⟨x⟩ := ‹Nonempty (Rule S U)›; obtain ⟨g⟩ := this
      refine ⟨(x, g), g.2, fun u g' hg' => ?_⟩
      have : c (u, ⟨g', hg'⟩) = ⊤ := iInf_eq_top.1 t _
      simp only [hc] at this; rw [this]; simp
    · obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t (hη m).ne')
      exact ⟨(x.1, x.2), x.2.2, fun u g hg => hx.le.trans (add_le_add_left (iInf_le c (u, ⟨g, hg⟩)) _)⟩
  choose f hf using pick
  let ν : ℕ → Measure (W × S) := fun m => Nat.rec μ (fun m ν => left (told B ν (f m ν).1) (f m ν).2) m
  have e : ∀ m, lived B μ (fun m => (f m (ν m)).1) (fun m => (f m (ν m)).2) m = ν m := fun m => by
    induction m with
    | zero => rfl
    | succ m ih => rw [lived, ih]
  refine ⟨fun m => (f m (ν m)).1, fun m => (f m (ν m)).2, fun m => ⟨(hf m (ν m)).1, fun u g hg => ?_⟩⟩
  have := (hf m (ν m)).2 u g hg
  rw [lived, e]; exact this

/-! ### Beside any agent with the whole record -/

/-- Nothing in the state but the prior. -/
noncomputable def blank (π : Measure W) (s : S) : Measure (W × S) := π.map fun w => (w, s)

lemma told_fst (ν : Measure (W × S)) [IsProbabilityMeasure ν] (u : Rule S U) (g : Rule (S × O) H') : (left (told B ν u) g).map Prod.fst = ν.map Prod.fst := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  rw [lintegral_map hF measurable_fst, lint_left _ g (F := fun x => F x.1) (hF.comp measurable_fst), lint_told ν u (F := fun x : W × (S × O) => F x.1) (by fun_prop), lintegral_map hF measurable_fst]
  exact lintegral_congr fun x => by simp

lemma lived_fst {π : Measure W} [IsProbabilityMeasure π] {s : S} (h0 : μ = blank π s) [IsProbabilityMeasure μ] (m : ℕ) : left (lived B μ act wr m) ⟨fun _ => s, measurable_const⟩ = μ := by
  have : (lived B μ act wr m).map Prod.fst = π := by
    induction m with
    | zero => rw [lived, h0, blank, Measure.map_map measurable_fst (by fun_prop)]; exact Measure.map_id
    | succ m ih => rw [lived, told_fst, ih]
  nth_rw 2 [h0]
  rw [blank, ← this, Measure.map_map (by fun_prop) measurable_fst]; rfl

/-- **From a blank start no honest state is worse than the start**, whatever was forgotten: neither for what isn't known, nor for the best agent. -/
lemma no_worse {π : Measure W} [IsProbabilityMeasure π] {s : S} (h0 : μ = blank π s) [IsProbabilityMeasure μ] (m n : ℕ) :
    cert B (lived B μ act wr m) ≤ cert B μ ∧ full B n (lived B μ act wr m) ≤ full B n μ := by
  have h := lived_fst (B := B) (act := act) (wr := wr) h0 m
  exact ⟨(cert_left _ _).trans (congrArg _ h).le, (full_left n _ _).trans (congrArg _ h).le⟩

lemma shares (N : ℕ) : ∑ j ∈ range N, ((j + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ ENNReal.ofReal (1 + Real.log N) := by
  have e : ∑ j ∈ range N, ((j + 1 : ℕ) : ℝ≥0∞)⁻¹ = ENNReal.ofReal (∑ j ∈ range N, ((j + 1 : ℕ) : ℝ)⁻¹) := by
    rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
    exact sum_congr rfl fun j _ => by rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]
  rw [e]
  refine ENNReal.ofReal_le_ofReal ?_
  have h : ∀ N : ℕ, ∑ j ∈ range (N + 1), ((j + 1 : ℕ) : ℝ)⁻¹ ≤ 1 + Real.log (N + 1 : ℕ) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have a0 : (0 : ℝ) < (N + 1 : ℕ) := by positivity
      have b0 : (0 : ℝ) < (N + 1 + 1 : ℕ) := by positivity
      have := Real.one_sub_inv_le_log_of_pos (div_pos b0 a0)
      rw [Real.log_div b0.ne' a0.ne', inv_div] at this
      have e : 1 - ((N + 1 : ℕ) : ℝ) / (N + 1 + 1 : ℕ) = ((N + 1 + 1 : ℕ) : ℝ)⁻¹ := by push_cast; field_simp; ring
      linarith
  rcases N with _ | N
  · simp
  · exact h N

lemma falls {y b : ℕ → ℝ≥0∞} {r : ℝ≥0} (hr : r < 1) : ∀ N m, (∀ j, m ≤ j → j < m + N → y (j + 1) ≤ r * y j + b j) → ∑ j ∈ range N, y (m + j) ≤ ((1 - r)⁻¹ : ℝ≥0) * (y m + ∑ j ∈ range N, b (m + j))
  | 0, _, _ => by simp
  | N + 1, m, h => by
    have r0 : (1 - r) ≠ 0 := (tsub_pos_of_lt hr).ne'
    set c := (1 - r)⁻¹ with hc
    have cr : 1 + c * r = c := by
      have : c * (1 - r) + c * r = c := by rw [← mul_add, tsub_add_cancel_of_le hr.le, mul_one]
      rwa [hc, inv_mul_cancel₀ r0] at this
    have ih := falls (b := b) hr N (m + 1) fun j h1 h2 => h j (by omega) (by omega)
    rw [sum_range_succ', sum_range_succ' (fun j => b (m + j))]
    have e : ∀ z : ℕ → ℝ≥0∞, ∑ j ∈ range N, z (m + (j + 1)) = ∑ j ∈ range N, z (m + 1 + j) := fun z => sum_congr rfl fun j _ => congrArg z (by ring)
    rw [e, e, add_zero]
    calc _ ≤ (c : ℝ≥0∞) * (r * y m + b m + ∑ j ∈ range N, b (m + 1 + j)) + y m := by
          refine add_le_add_left (ih.trans ?_) _; gcongr; exact h m le_rfl (by omega)
      _ = ((1 + c * r : ℝ≥0) : ℝ≥0∞) * y m + c * (∑ j ∈ range N, b (m + 1 + j) + b m) := by push_cast; ring
      _ = _ := by rw [cr]; ring

/-- **2. What is asked of ways and writes.** At its state after `m` episodes some way with some write it may make brings `loss now + (m + 1) · (what isn't known after the write)` to `R` times the best agent's loss from there, the part `r` of what isn't known now, and `b m`: what the write gives away beyond that. -/
def Helps (B : Body W U O) (G : ℕ → Set (Rule (S × O) S)) (R r : ℝ≥0) (b : ℕ → ℝ≥0∞) (ν : ℕ → Measure (W × S)) (m : ℕ) : Prop :=
  ∃ u, ∃ g ∈ G m, lacks B (ν m) u + (m + 1 : ℕ) * cert B (left (told B (ν m) u) g) ≤ R * full B (m + 1) (ν m) + (m + 1 : ℕ) * (r * cert B (ν m) + b m)

/-- **The line with a small memory, beside any agent with the whole record.** What the writes give away is counted once each, over `1 - r`. Nothing else is lost by forgetting. -/
theorem near {π : Measure W} [IsProbabilityMeasure π] {s : S} (h0 : μ = blank π s) [IsProbabilityMeasure μ] (hk : ∀ m, keep ∈ G m) (h : Line B G η μ act wr) {R r : ℝ≥0} (hr : r < 1) {b : ℕ → ℝ≥0∞} {N : ℕ} (hN : 0 < N)
    (hh : ∀ m < N, Helps B G R r b (lived B μ act wr) m) :
    loses B μ act wr N ≤ 2 * ((1 - r)⁻¹ : ℝ≥0) * ((1 + R * ENNReal.ofReal (1 + Real.log N)) * full B N μ + ∑ m ∈ range N, b m + ∑ m ∈ range N, η m) + ∑ m ∈ range N, η m := by
  set y := fun m => cert B (lived B μ act wr m) with hy
  set V := full B N μ with hV
  have mono : Monotone fun n => full B n μ := monotone_nat_of_le_succ fun n => full_mono n μ
  have step : ∀ m < N, y (m + 1) ≤ r * y m + (R * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * V + b m + η m) := fun m hm => by
    obtain ⟨u, g, hg, a⟩ := hh m hm
    have M0 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by simp
    have M1 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ ⊤ := by simp
    have c1 : (m + 1 : ℕ) * y (m + 1) ≤ R * V + (m + 1 : ℕ) * (r * y m + b m) + (m + 1 : ℕ) * η m := by
      calc (m + 1 : ℕ) * y (m + 1) ≤ _ := le_add_self.trans ((h m).2 u g hg)
        _ ≤ _ := by
          refine add_le_add (a.trans ?_) (le_mul_of_one_le_left' (by exact_mod_cast Nat.le_add_left 1 m))
          gcongr
          exact (no_worse h0 m (m + 1)).2.trans (mono (by omega))
    have c2 := mul_le_mul_right c1 ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
    rw [← mul_assoc, ENNReal.inv_mul_cancel M0 M1, one_mul, mul_add, mul_add, ← mul_assoc _ _ (r * y m + b m), ← mul_assoc _ _ (η m), ENNReal.inv_mul_cancel M0 M1, one_mul, one_mul] at c2
    exact c2.trans (le_of_eq (by ring))
  have sum := falls (y := y) (b := fun m => R * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * V + b m + η m) hr N 0 fun j _ hj => step j (by omega)
  simp only [zero_add] at sum
  rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← mul_sum] at sum
  have y0 : y 0 ≤ V := (cert_full μ).trans (mono hN)
  refine (twice hk h N).trans (add_le_add_left ?_ _)
  rw [mul_assoc]
  refine mul_le_mul_right (sum.trans (mul_le_mul_right ?_ _)) _
  calc _ ≤ V + (R * ENNReal.ofReal (1 + Real.log N) * V + ∑ m ∈ range N, b m + ∑ m ∈ range N, η m) := by gcongr; exact shares N
    _ = _ := by ring

/-- **A write may give away a share of what ISN'T known.** Let the way `u` with all it shows bring it to the part `r`, and the write then give away the part `ε` of what still isn't known, and `b m`. That is `Helps` with `(1 + ε) r`: free, as long as this is under one. -/
lemma share_free {ν : ℕ → Measure (W × S)} {m : ℕ} {R r ε : ℝ≥0} {b : ℕ → ℝ≥0∞} {u : Rule S U} {g : Rule (S × O) S} (hg : g ∈ G m)
    (ask : lacks B (ν m) u + (m + 1 : ℕ) * cert B (told B (ν m) u) ≤ R * full B (m + 1) (ν m) + (m + 1 : ℕ) * (r * cert B (ν m)))
    (write : cert B (left (told B (ν m) u) g) ≤ (1 + ε) * cert B (told B (ν m) u) + b m) : Helps B G ((1 + ε) * R) ((1 + ε) * r) b ν m := by
  refine ⟨u, g, hg, ?_⟩
  calc _ ≤ (1 + ε) * lacks B (ν m) u + (m + 1 : ℕ) * ((1 + ε) * cert B (told B (ν m) u) + b m) := by
        gcongr; exact le_mul_of_one_le_left' le_self_add
    _ = (1 + ε) * (lacks B (ν m) u + (m + 1 : ℕ) * cert B (told B (ν m) u)) + (m + 1 : ℕ) * b m := by ring
    _ ≤ (1 + ε) * (R * full B (m + 1) (ν m) + (m + 1 : ℕ) * (r * cert B (ν m))) + (m + 1 : ℕ) * b m := by gcongr
    _ = _ := by push_cast; ring

/-- **But not a share of what IS known.** If after `m` episodes the state is blank with a chance of at least `ε m`, whatever the world, then any agent on such a memory, the line or not, loses at least `Σ ε m` times what isn't known at the start. -/
theorem faded {π : Measure W} [IsProbabilityMeasure π] {s : S} (h0 : μ = blank π s) {ε : ℕ → ℝ≥0∞} {N : ℕ} (hf : ∀ m < N, ε m • blank π s ≤ lived B μ act wr m) : (∑ m ∈ range N, ε m) * cert B μ ≤ loses B μ act wr N := by
  rw [sum_mul]
  refine sum_le_sum fun m hm => ?_
  calc ε m * cert B μ ≤ ε m * lacks B μ (act m) := by gcongr; exact iInf_le _ _
    _ = ∫⁻ x, B.lack (x.1, (act m).1 x.2) ∂(ε m • blank π s) := by rw [lintegral_smul_measure, ← h0]; rfl
    _ ≤ _ := lintegral_mono' (hf m (mem_range.1 hm)) le_rfl

/-- While one who asks once and holds what was shown loses that ask, and then what isn't known after it. -/
theorem holds : ∀ n (ν : Measure (W × S)) [IsProbabilityMeasure ν] (u : Rule S U), full B (n + 1) ν ≤ lacks B ν u + n * cert B (told B ν u) := by
  have stay : ∀ n {H : Type v} [MeasurableSpace H] (ν : Measure (W × H)) [IsProbabilityMeasure ν], full B n ν ≤ n * cert B ν := by
    intro n
    induction n with
    | zero => intro H _ ν _; simp [full]
    | succ n ih =>
      intro H _ ν _
      have : ∀ u, full B (n + 1) ν ≤ lacks B ν u + n * cert B ν := fun u => (iInf_le _ u).trans (by
        gcongr
        refine (full_left n _ (keep (S := H) (O := O))).trans ?_
        rw [kept]; exact ih ν)
      have := le_iInf this
      rw [← ENNReal.iInf_add] at this
      exact this.trans (le_of_eq (by rw [← cert]; push_cast; ring))
  exact fun n ν _ u => (iInf_le _ u).trans (by gcongr; exact stay n _)

/-- A write that wipes the state with a chance of at least `ε` in any world, at any state, whatever is done: then after it the state is blank with that chance. -/
lemma drops {π : Measure W} [IsProbabilityMeasure π] {s : S} (h0 : μ = blank π s) [IsProbabilityMeasure μ] {ε : ℝ≥0∞} [MeasurableSingletonClass S] (m : ℕ) (hd : ∀ w u s', ε ≤ B.see (w, u) {o | (wr m).1 (s', o) = s}) : ε • blank π s ≤ lived B μ act wr (m + 1) := by
  refine Measure.le_iff.2 fun A hA => ?_
  set F : W × S → ℝ≥0∞ := A.indicator 1 with hF
  have mF : Measurable F := measurable_one.indicator hA
  have e : ∀ ν : Measure (W × S), ν A = ∫⁻ x, F x ∂ν := fun ν => (lintegral_indicator_one hA).symm
  have a1 : blank π s A = ∫⁻ x, F (x.1, s) ∂lived B μ act wr m := by
    have := congrArg (fun ν : Measure (W × S) => ν A) (lived_fst (B := B) (act := act) (wr := wr) h0 m)
    rw [← h0, ← this, e, lint_left _ _ mF]
  rw [smul_apply, smul_eq_mul, a1, e, lived, lint_left _ _ mF, lint_told _ _ (F := fun x : W × (S × O) => F (x.1, (wr m).1 x.2)) (mF.comp (left_meas _)), ← lintegral_const_mul _ (by fun_prop)]
  refine lintegral_mono fun x => ?_
  have mD : MeasurableSet {o | (wr m).1 (x.2, o) = s} := ((wr m).2.comp (by fun_prop : Measurable fun o : O => (x.2, o))) (measurableSet_singleton s)
  calc ε * F (x.1, s) ≤ B.see (x.1, (act m).1 x.2) {o | (wr m).1 (x.2, o) = s} * F (x.1, s) := by gcongr; exact hd _ _ _
    _ = ∫⁻ o, {o | (wr m).1 (x.2, o) = s}.indicator (fun _ => F (x.1, s)) o ∂B.see (x.1, (act m).1 x.2) := by rw [lintegral_indicator_const mD, mul_comm]
    _ ≤ _ := lintegral_mono fun o => by
      by_cases h : (wr m).1 (x.2, o) = s
      · rw [Set.indicator_of_mem (by exact h)]; simp only [h]; exact le_rfl
      · rw [Set.indicator_of_notMem (by exact h)]; exact zero_le

end Any

/-! ### A write that wipes with a fixed chance: a factor of the order of `N` -/

section Bit
local instance : MeasurableSpace (Option Bool) := ⊤
local instance : DiscreteMeasurableSpace (Option Bool) := ⟨fun _ => trivial⟩

/-- One bit, even odds. To ask (`none`) loses 1 and shows it; to guess loses 1 if wrong and shows nothing. A draw comes with each episode, `true` with the chance `ε`. -/
noncomputable def bit (ε : ℝ≥0) (hε : ε ≤ 1) : Body Bool (Option Bool) (Bool × Bool) where
  lack x := if x.2 = some x.1 then 0 else 1
  meas := Measurable.of_discrete
  see := Kernel.ofFunOfCountable fun x => (Measure.dirac (if x.2 = none then x.1 else false)).prod ((ε : ℝ≥0∞) • Measure.dirac true + (1 - ε : ℝ≥0) • Measure.dirac false)
  one := ⟨fun x => by
    have : IsProbabilityMeasure ((ε : ℝ≥0∞) • Measure.dirac true + (1 - ε : ℝ≥0) • Measure.dirac false : Measure Bool) := ⟨by
      simp only [add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one, ENNReal.smul_def]; exact_mod_cast add_tsub_cancel_of_le hε⟩
    show IsProbabilityMeasure (Measure.prod _ _); infer_instance⟩

noncomputable def even : Measure Bool := (2⁻¹ : ℝ≥0∞) • Measure.dirac true + (2⁻¹ : ℝ≥0∞) • Measure.dirac false
instance : IsProbabilityMeasure even := ⟨by simp [even, ENNReal.inv_two_add_inv_two]⟩

/-- **To lose a fixed share of what is known each episode costs a factor of the order of `N`**, whatever the agent on that memory does. The best agent that holds the record loses 1 at most in its whole life. -/
theorem wiped (ε : ℝ≥0) (hε : ε ≤ 1) (act : ℕ → Rule (Option Bool) (Option Bool)) (wr : ℕ → Rule (Option Bool × (Bool × Bool)) (Option Bool)) (hw : ∀ m s x, (wr m).1 (s, (x, true)) = none) (N : ℕ) :
    full (bit ε hε) (N + 1) (blank even (none : Option Bool)) ≤ 1 ∧ (N + 1 : ℕ) * ((ε : ℝ≥0∞) / 2) ≤ loses (bit ε hε) (blank even none) act wr (N + 1) := by
  have mp : IsProbabilityMeasure (blank even (none : Option Bool)) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have two : ∀ F : Bool × Option Bool → ℝ≥0∞, ∫⁻ x, F x ∂blank even none = 2⁻¹ * F (true, none) + 2⁻¹ * F (false, none) := fun F => by
    rw [blank, lintegral_map Measurable.of_discrete (by fun_prop), even]; simp
  constructor
  · refine (holds N _ ⟨fun _ => none, measurable_const⟩).trans ?_
    have z : cert (bit ε hε) (told (bit ε hε) (blank even (none : Option Bool)) ⟨fun _ => none, measurable_const⟩) = 0 := by
      refine le_antisymm ((iInf_le _ ⟨fun r => some r.2.1, Measurable.of_discrete⟩).trans ?_) zero_le
      rw [lacks, lint_told _ _ Measurable.of_discrete, two]
      have : ∀ w : Bool, ∫⁻ o : Bool × Bool, (bit ε hε).lack (w, some o.1) ∂(bit ε hε).see (w, none) = 0 := fun w => by
        have e : (bit ε hε).see (w, none) = (Measure.dirac w).prod ((ε : ℝ≥0∞) • Measure.dirac true + (1 - ε : ℝ≥0) • Measure.dirac false) := by simp [bit, Kernel.ofFunOfCountable]
        rw [e, Measure.dirac_prod, lintegral_map Measurable.of_discrete (by fun_prop)]; simp [bit]
      simp only [this]; simp
    rw [z, mul_zero, add_zero, lacks, two]; simp [bit, ENNReal.inv_two_add_inv_two]
  · have half : 2⁻¹ ≤ cert (bit ε hε) (blank even (none : Option Bool)) := le_iInf fun u => by
      rw [lacks, two]
      rcases h : u.1 none with _ | _ | _ <;> simp [bit, ENNReal.inv_two_add_inv_two]
    have f := faded (B := bit ε hε) (act := act) (wr := wr) (s := none) (π := even) rfl (ε := fun _ => (ε : ℝ≥0∞)) (N := N + 1) fun m _ => by
      rcases m with _ | m
      · refine Measure.le_iff.2 fun A _ => ?_
        rw [smul_apply, smul_eq_mul, lived]; exact mul_le_of_le_one_left' (by exact_mod_cast hε)
      · refine drops rfl m fun w u s' => ?_
        have sub : (Set.univ ×ˢ {true} : Set (Bool × Bool)) ⊆ {o | (wr m).1 (s', o) = none} := by rintro ⟨x, y⟩ ⟨_, h⟩; rw [Set.mem_singleton_iff] at h; simp only at h; subst h; exact hw m s' x
        refine le_trans ?_ (measure_mono sub)
        have e : (bit ε hε).see (w, u) = (Measure.dirac (if u = none then w else false)).prod ((ε : ℝ≥0∞) • Measure.dirac true + (1 - ε : ℝ≥0) • Measure.dirac false) := by simp [bit, Kernel.ofFunOfCountable]
        rw [e, Measure.prod_prod, measure_univ, one_mul]; simp
    refine le_trans ?_ f
    rw [sum_const, card_range, nsmul_eq_mul, mul_assoc, div_eq_mul_inv]; gcongr
end Bit
/-! ## Beliefs in directions, a square top, `k` numbers held -/

section Square
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- What one direction costs the best agent beyond its first episode: `M` episodes, price `a`, weight `d`, `p` known at first. It is told up to `√(M d / a)` at once, or nothing. -/
noncomputable def upto (a d p M : ℝ) : ℝ := max p √(M * d / a)
noncomputable def phi (a d p M : ℝ) : ℝ := a * (upto a d p M - p) + M * d / upto a d p M

lemma upto_pos {a d p M : ℝ} (hp : 0 < p) : 0 < upto a d p M := hp.trans_le (le_max_left _ _)

lemma phi_least {a d p M : ℝ} (ha : 0 < a) (hd : 0 ≤ d) (hp : 0 < p) (hM : 0 ≤ M) {x : ℝ} (hx : p ≤ x) : phi a d p M ≤ a * (x - p) + M * d / x := by
  have x0 := hp.trans_le hx
  set r := √(M * d / a) with hr
  have r0 : 0 ≤ r := Real.sqrt_nonneg _
  have r2 : a * r ^ 2 = M * d := by rw [hr, Real.sq_sqrt (by positivity)]; field_simp
  rw [phi, upto, ← hr, ← r2]
  rcases le_total p r with h | h
  · have r1 := hp.trans_le h
    rw [max_eq_right h, show a * r ^ 2 / r = a * r by field_simp, ← sub_nonneg]
    have : a * (x - p) + a * r ^ 2 / x - (a * (r - p) + a * r) = a * (x - r) ^ 2 / x := by field_simp; ring
    rw [this]; positivity
  · rw [max_eq_left h, ← sub_nonneg]
    have : a * (x - p) + a * r ^ 2 / x - (a * (p - p) + a * r ^ 2 / p) = a * (x - p) * (x * p - r ^ 2) / (x * p) := by field_simp; ring
    rw [this]
    have : 0 ≤ x * p - r ^ 2 := by nlinarith
    have : 0 ≤ x - p := by linarith
    positivity

lemma phi_nonneg {a d p M : ℝ} (ha : 0 < a) (hd : 0 ≤ d) (hp : 0 < p) (hM : 0 ≤ M) : 0 ≤ phi a d p M := by
  have := upto_pos (a := a) (d := d) (M := M) hp
  have : 0 ≤ upto a d p M - p := sub_nonneg.2 (le_max_left _ _)
  unfold phi; positivity

/-- It grows at least as the root of the length: so a sum of `phi M / M` has no log. -/
lemma phi_root {a d p M N : ℝ} (ha : 0 < a) (hd : 0 ≤ d) (hp : 0 < p) (hM : 0 ≤ M) (hN : 0 < N) (h : M ≤ N) : phi a d p M ≤ √(M / N) * phi a d p N := by
  set l := √(M / N) with hl
  have l0 : 0 ≤ l := Real.sqrt_nonneg _
  have l2 : M = l ^ 2 * N := by rw [hl, Real.sq_sqrt (by positivity)]; field_simp
  have l1 : l ≤ 1 := by rw [hl]; exact Real.sqrt_le_one.2 (by rw [div_le_one hN]; exact h)
  set P := upto a d p N with hP
  have P0 : 0 < P := upto_pos hp
  have Pp : p ≤ P := le_max_left _ _
  have e : l * phi a d p N = l * (a * (P - p)) + l * N * d / P := by rw [phi, ← hP]; ring
  rw [e]
  rcases le_total p (l * P) with c | c
  · refine (phi_least ha hd hp hM c).trans ?_
    have lp : 0 < l := by by_contra x; have : l = 0 := le_antisymm (not_lt.1 x) l0; rw [this] at c; linarith
    have : M * d / (l * P) = l * N * d / P := by rw [l2]; field_simp
    rw [this]; have : 0 ≤ a * p * (1 - l) := mul_nonneg (by positivity) (by linarith); nlinarith
  · refine (phi_least ha hd hp hM le_rfl).trans ?_
    have : M * d / p ≤ l * N * d / P := by
      rw [div_le_div_iff₀ hp P0, l2]
      calc l ^ 2 * N * d * P = l * N * d * (l * P) := by ring
        _ ≤ _ := by gcongr
    have : 0 ≤ l * (a * (P - p)) := mul_nonneg l0 (mul_nonneg ha.le (by linarith)); linarith

lemma roots (N : ℕ) : ∑ m ∈ range N, (√((m + 1 : ℕ) : ℝ))⁻¹ ≤ 2 * √(N : ℝ) := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [sum_range_succ]
    set u := √(N : ℝ) with hu
    set v := √((N + 1 : ℕ) : ℝ) with hv
    have v0 : 0 < v := Real.sqrt_pos.2 (by positivity)
    have u0 : 0 ≤ u := Real.sqrt_nonneg _
    have e : v ^ 2 = u ^ 2 + 1 := by rw [hu, hv, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]; push_cast; ring
    have : v⁻¹ ≤ 2 * v - 2 * u := by rw [inv_le_iff_one_le_mul₀ v0]; nlinarith [sq_nonneg (v - u)]
    linarith

/-- The best agent's loss over `M` episodes, but for the first morning. -/
noncomputable def Phi (a d p : ι → ℝ) (M : ℝ) : ℝ := ∑ i, phi (a i) (d i) (p i) M

variable {a d p : ι → ℝ}

lemma Phi_shares (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) (hp : ∀ i, 0 < p i) (N : ℕ) : ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ)⁻¹ * Phi a d p (m + 1 : ℕ) ≤ 2 * Phi a d p N := by
  rcases Nat.eq_zero_or_pos N with h | hN
  · subst h; simp only [range_zero, sum_empty, Nat.cast_zero]; rw [Phi]; exact mul_nonneg zero_le_two (sum_nonneg fun i _ => phi_nonneg (ha i) (hd i) (hp i) le_rfl)
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have P0 : 0 ≤ Phi a d p N := sum_nonneg fun i _ => phi_nonneg (ha i) (hd i) (hp i) N0.le
  have s0 := Real.sqrt_pos.2 N0
  calc _ ≤ ∑ m ∈ range N, (√((m + 1 : ℕ) : ℝ))⁻¹ * ((√(N : ℝ))⁻¹ * Phi a d p N) := by
        refine sum_le_sum fun m hm => ?_
        have m0 : (0 : ℝ) < (m + 1 : ℕ) := by positivity
        have : Phi a d p (m + 1 : ℕ) ≤ √((m + 1 : ℕ) / N) * Phi a d p N := by
          rw [Phi, Phi, mul_sum]; exact sum_le_sum fun i _ => phi_root (ha i) (hd i) (hp i) m0.le N0 (by exact_mod_cast mem_range.1 hm)
        refine (mul_le_mul_of_nonneg_left this (by positivity)).trans (le_of_eq ?_)
        have q0 := Real.sqrt_pos.2 m0
        rw [Real.sqrt_div m0.le]; nth_rw 1 [← Real.sq_sqrt m0.le]; field_simp
    _ ≤ 2 * √(N : ℝ) * ((√(N : ℝ))⁻¹ * Phi a d p N) := by rw [← sum_mul]; gcongr; exact roots N
    _ = _ := by field_simp

/-! ### The agent -/

/-- What isn't known when `q i` is known in the direction `i`, by the weights `d`. For a normal belief and the top `Σ d i · y i ^ 2` this is `cert` (`square_cert`). -/
noncomputable def lies (d q : ι → ℝ) : ℝ := ∑ i, d i / q i

/-- After a write that holds the directions `T`: what was known and told there, and the prior elsewhere. -/
def hold (p q t : ι → ℝ) (T : Finset ι) : ι → ℝ := fun i => if i ∈ T then q i + t i else p i

/-- What is known after `m` episodes, by the tellings `t` and the writes `T`. -/
def state (p : ι → ℝ) (t : ℕ → ι → ℝ) (T : ℕ → Finset ι) : ℕ → ι → ℝ
  | 0 => p
  | m + 1 => hold p (state p t T m) (t m) (T m)

/-- **One line for tellings and writes**, `k` directions held at most: after `m` episodes, how much to be told in each direction and which to hold, with the least of `price + (m + 1) · (what isn't known then)`. No rule says what to forget. -/
def Few (k : ℕ) (a d p : ι → ℝ) (t : ℕ → ι → ℝ) (T : ℕ → Finset ι) : Prop :=
  ∀ m, (T m).card ≤ k ∧ (∀ i, 0 ≤ t m i) ∧ ∀ T' : Finset ι, T'.card ≤ k → ∀ t' : ι → ℝ, (∀ i, 0 ≤ t' i) →
    ∑ i, a i * t m i + (m + 1 : ℕ) * lies d (state p t T (m + 1)) ≤ ∑ i, a i * t' i + (m + 1 : ℕ) * lies d (hold p (state p t T m) t' T')

/-- What it loses in `N` episodes. -/
noncomputable def costs (a d p : ι → ℝ) (t : ℕ → ι → ℝ) (T : ℕ → Finset ι) (N : ℕ) : ℝ := ∑ m ∈ range N, (∑ i, a i * t m i + lies d (state p t T m))

variable {k : ℕ} {t : ℕ → ι → ℝ} {T : ℕ → Finset ι}

lemma state_ge (h : Few k a d p t T) : ∀ m i, p i ≤ state p t T m i
  | 0, _ => le_rfl
  | m + 1, i => by
    have := state_ge h m i; have := (h m).2.1 i
    simp only [state, hold]; split_ifs <;> linarith

lemma state_held (h : Few k a d p t T) (m : ℕ) : ∃ T₀ : Finset ι, T₀.card ≤ k ∧ hold p (state p t T m) 0 T₀ = state p t T m := by
  rcases m with _ | m
  · exact ⟨∅, by simp, by funext i; simp [hold, state]⟩
  · refine ⟨T m, (h m).1, ?_⟩
    funext i; simp only [hold, state, Pi.zero_apply, add_zero]; split_ifs <;> rfl

lemma paid (h : Few k a d p t T) (N : ℕ) : costs a d p t T N + N * lies d (state p t T N) ≤ 2 * ∑ m ∈ range N, lies d (state p t T m) := by
  induction N with
  | zero => simp [costs]
  | succ N ih =>
    obtain ⟨T₀, c, e⟩ := state_held h N
    have := (h N).2.2 T₀ c 0 (fun _ => le_rfl)
    rw [e] at this
    simp only [Pi.zero_apply, mul_zero, sum_const_zero, zero_add] at this
    rw [costs, sum_range_succ, sum_range_succ, ← costs]
    push_cast at this ⊢; linarith

/-- Whatever is held now, asking to the right size in the directions `S` brings the line under what the best agent pays there, and what lies open outside `S`. -/
lemma reached (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) (hp : ∀ i, 0 < p i) (h : Few k a d p t T) {S : Finset ι} (hS : S.card ≤ k) (m : ℕ) :
    (m + 1 : ℕ) * lies d (state p t T (m + 1)) ≤ Phi a d p (m + 1 : ℕ) + (m + 1 : ℕ) * ∑ i ∈ Sᶜ, d i / p i := by
  have M0 : (0 : ℝ) < (m + 1 : ℕ) := by positivity
  set M : ℝ := ((m + 1 : ℕ) : ℝ) with hM
  set q := state p t T m with hq
  have qp : ∀ i, p i ≤ q i := state_ge h m
  let t' : ι → ℝ := fun i => if i ∈ S then max 0 (upto (a i) (d i) (p i) M - q i) else 0
  have t0 : ∀ i, 0 ≤ t' i := fun i => by simp only [t']; split_ifs <;> simp
  have o := (h m).2.2 S hS t' t0
  have st : 0 ≤ ∑ i, a i * t m i := sum_nonneg fun i _ => mul_nonneg (ha i).le ((h m).2.1 i)
  refine (by linarith : _ ≤ _).trans (?_ : ∑ i, a i * t' i + M * lies d (hold p q t' S) ≤ _)
  rw [lies, mul_sum, ← sum_add_distrib, Phi, ← sum_add_sum_compl S, mul_sum, ← sum_add_sum_compl S (fun i => phi (a i) (d i) (p i) M), add_assoc]
  refine add_le_add (sum_le_sum fun i hi => ?_) ?_
  · have P0 := upto_pos (a := a i) (d := d i) (M := M) (hp i)
    have Pp : p i ≤ upto (a i) (d i) (p i) M := le_max_left _ _
    simp only [t', hold, ite_eq_left hi]
    rw [phi]
    rcases le_total (upto (a i) (d i) (p i) M) (q i) with c | c
    · rw [max_eq_left (by linarith), mul_zero, add_zero, zero_add]
      have := mul_nonneg (ha i).le (sub_nonneg.2 Pp)
      have := div_le_div_of_nonneg_left (mul_nonneg M0.le (hd i)) P0 c
      rw [← mul_div_assoc]; linarith
    · rw [max_eq_right (by linarith), add_sub_cancel, ← mul_div_assoc]
      have := mul_le_mul_of_nonneg_left (sub_le_sub_left (qp i) (upto (a i) (d i) (p i) M)) (ha i).le
      linarith
  · refine (sum_le_sum (g := fun i => M * (d i / p i)) fun i hi => ?_).trans (le_add_of_nonneg_left (sum_nonneg fun i _ => phi_nonneg (ha i) (hd i) (hp i) M0.le))
    simp only [t', hold, ite_eq_right (mem_compl.1 hi)]; simp

/-- **3. The line with `k` directions held**: at most `4` times what the best agent with the whole record loses, twice its first morning, and twice `N` times what lies open outside ANY `k` directions one names. No log; the agent isn't told `N`, nor which. -/
theorem held (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) (hp : ∀ i, 0 < p i) (h : Few k a d p t T) {S : Finset ι} (hS : S.card ≤ k) (N : ℕ) :
    costs a d p t T N ≤ 2 * lies d p + 4 * Phi a d p N + 2 * N * ∑ i ∈ Sᶜ, d i / p i := by
  have pos : ∀ m, 0 ≤ lies d (state p t T m) := fun m => sum_nonneg fun i _ => div_nonneg (hd i) ((hp i).le.trans (state_ge h m i))
  have o0 : 0 ≤ ∑ i ∈ Sᶜ, d i / p i := sum_nonneg fun i _ => div_nonneg (hd i) (hp i).le
  have one : ∀ m, lies d (state p t T (m + 1)) ≤ ((m + 1 : ℕ) : ℝ)⁻¹ * Phi a d p (m + 1 : ℕ) + ∑ i ∈ Sᶜ, d i / p i := fun m => by
    have M0 : (0 : ℝ) < (m + 1 : ℕ) := by positivity
    have := mul_le_mul_of_nonneg_left (reached ha hd hp h hS m) (inv_pos.2 M0).le
    rwa [← mul_assoc, inv_mul_cancel₀ M0.ne', one_mul, mul_add, ← mul_assoc _ _ (∑ i ∈ Sᶜ, d i / p i), inv_mul_cancel₀ M0.ne', one_mul] at this
  have sum : ∑ m ∈ range N, lies d (state p t T m) ≤ lies d p + (2 * Phi a d p N + N * ∑ i ∈ Sᶜ, d i / p i) := by
    calc _ ≤ ∑ m ∈ range (N + 1), lies d (state p t T m) := by rw [sum_range_succ]; linarith [pos N]
      _ = ∑ m ∈ range N, lies d (state p t T (m + 1)) + lies d p := by rw [sum_range_succ']; rfl
      _ ≤ ∑ m ∈ range N, (((m + 1 : ℕ) : ℝ)⁻¹ * Phi a d p (m + 1 : ℕ) + ∑ i ∈ Sᶜ, d i / p i) + lies d p := by gcongr with m; exact one m
      _ ≤ _ := by rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]; linarith [Phi_shares ha hd hp N]
  have := paid h N
  have := mul_nonneg (Nat.cast_nonneg (α := ℝ) N) (pos N)
  linarith

/-- There is such an agent. -/
theorem held_exists (k : ℕ) (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) (hp : ∀ i, 0 < p i) : ∃ t T, Few k a d p t T := by
  have pick : ∀ (m : ℕ) (q : ι → ℝ), (∀ i, p i ≤ q i) → ∃ x : (ι → ℝ) × Finset ι, x.2.card ≤ k ∧ (∀ i, 0 ≤ x.1 i) ∧ ∀ T' : Finset ι, T'.card ≤ k → ∀ t' : ι → ℝ, (∀ i, 0 ≤ t' i) →
      ∑ i, a i * x.1 i + (m + 1 : ℕ) * lies d (hold p q x.1 x.2) ≤ ∑ i, a i * t' i + (m + 1 : ℕ) * lies d (hold p q t' T') := by
    intro m q hq
    have M0 : (0 : ℝ) < (m + 1 : ℕ) := by positivity
    set M : ℝ := ((m + 1 : ℕ) : ℝ) with hM
    let b : Finset ι → ι → ℝ := fun T i => if i ∈ T then upto (a i) (d i) (q i) M - q i else 0
    let c : Finset ι → ℝ := fun T => ∑ i, a i * b T i + M * lies d (hold p q (b T) T)
    have b0 : ∀ T i, 0 ≤ b T i := fun T i => by simp only [b]; split_ifs <;> simp [upto]
    have best : ∀ T (t' : ι → ℝ), (∀ i, 0 ≤ t' i) → c T ≤ ∑ i, a i * t' i + M * lies d (hold p q t' T) := fun T t' ht => by
      simp only [c, lies, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      simp only [b, hold]
      split_ifs with hi
      · have := phi_least (ha i) (hd i) ((hp i).trans_le (hq i)) M0.le (x := q i + t' i) (by linarith [ht i])
        rw [phi] at this; rw [add_sub_cancel, ← mul_div_assoc, ← mul_div_assoc]; simpa using this
      · have := mul_nonneg (ha i).le (ht i); simp only [mul_zero]; linarith
    obtain ⟨T, hT, hm⟩ := exists_min_image (univ.filter fun T : Finset ι => T.card ≤ k) c ⟨∅, by simp⟩
    exact ⟨(b T, T), (mem_filter.1 hT).2, b0 T, fun T' h' t' ht => (hm T' (mem_filter.2 ⟨mem_univ _, h'⟩)).trans (best T' t' ht)⟩
  let f : ℕ → (ι → ℝ) → (ι → ℝ) × Finset ι := fun m q => if h : ∀ i, p i ≤ q i then (pick m q h).choose else (0, ∅)
  let q : ℕ → ι → ℝ := fun m => Nat.rec p (fun m q => hold p q (f m q).1 (f m q).2) m
  have q1 : ∀ m, q (m + 1) = hold p (q m) (f m (q m)).1 (f m (q m)).2 := fun m => rfl
  have ge : ∀ m i, p i ≤ q m i := fun m => by
    induction m with
    | zero => exact fun i => le_rfl
    | succ m ih =>
      intro i
      have g := (pick m (q m) ih).choose_spec.2.1 i
      have e : f m (q m) = (pick m (q m) ih).choose := dite_eq_left ih
      rw [q1, e]; simp only [hold]; split_ifs
      · linarith [ih i]
      · exact le_rfl
  have e : ∀ m, state p (fun m => (f m (q m)).1) (fun m => (f m (q m)).2) m = q m := fun m => by
    induction m with
    | zero => rfl
    | succ m ih => rw [state, ih, q1]
  refine ⟨fun m => (f m (q m)).1, fun m => (f m (q m)).2, fun m => ?_⟩
  have g := (pick m (q m) (ge m)).choose_spec
  have e' : f m (q m) = (pick m (q m) (ge m)).choose := dite_eq_left (ge m)
  rw [state, e]; simp only [e']; exact g

/-- **Few are enough** where the rest isn't worth asking for in the whole life: `N d i ≤ a i p i ^ 2`. The best agent, with all the record it likes, asks nothing there either. -/
lemma few (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) (hp : ∀ i, 0 < p i) {S : Finset ι} (N : ℕ) (h : ∀ i ∉ S, N * d i ≤ a i * p i ^ 2) : N * ∑ i ∈ Sᶜ, d i / p i ≤ Phi a d p N := by
  rw [mul_sum, Phi, ← sum_add_sum_compl S (fun i => phi (a i) (d i) (p i) N)]
  refine (sum_le_sum fun i hi => ?_).trans (le_add_of_nonneg_left (sum_nonneg fun i _ => phi_nonneg (ha i) (hd i) (hp i) (Nat.cast_nonneg N)))
  have : √(N * d i / a i) ≤ p i := Real.sqrt_le_iff.2 ⟨(hp i).le, by rw [div_le_iff₀ (ha i)]; linarith [h i (mem_compl.1 hi)]⟩
  rw [phi, upto, max_eq_left this, sub_self, mul_zero, zero_add, mul_div_assoc]
end Square

/-! ### Any agent with the whole record, any memory of `k` numbers -/

section Rivals
open BentBelief (law Plan mv)
open ByDirection (lose hope)
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {a d : ι → ℝ} {k : ℕ}

/-- The top that is a square: an act `x` pays `Σ d i · (2 x i y i - x i ^ 2)`, so the best pays this and `x` loses `Σ d i (y i - x i) ^ 2`. -/
def square (d : ι → ℝ) (y : ι → ℝ) : ℝ := ∑ i, d i * y i ^ 2

lemma square_int (m : ι → ℝ) (w : ι → ℝ≥0) (i : ι) : Integrable (fun y : ι → ℝ => d i * y i ^ 2) (law m w) :=
  (integrable_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := fun x : ℝ => x ^ 2) (by simpa using (memLp_id_gaussianReal (μ := m i) (v := w i) 2).integrable_sq)).const_mul _

/-- Then what isn't known hangs on how much is known alone, not on the mean. -/
lemma square_cert (m : ι → ℝ) (w : ι → ℝ≥0) : ByDirection.cert (square d) m w = ∑ i, d i * w i := by
  rw [ByDirection.cert, hope]
  simp only [square]
  rw [integral_finsetSum _ fun i _ => square_int m w i, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  have e := integral_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := fun x : ℝ => x ^ 2) (by fun_prop)
  rw [integral_const_mul, law, e, Adapting.second]; ring

lemma square_open (m : ι → ℝ) (q : ι → ℝ≥0) : ByDirection.cert (square d) m q⁻¹ = lies d fun i => q i := by
  rw [square_cert, lies]; exact sum_congr rfl fun i _ => by simp [div_eq_mul_inv]

/-- **What any agent with the whole record loses at least**, whatever it asks by what it was told. -/
theorem whole_floor (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) : ∀ n (s : Plan ι n) (m : ι → ℝ) {p : ι → ℝ≥0}, (∀ i, 0 < p i) → ENNReal.ofReal (Phi a d (fun i => p i) n) ≤ lose (square d) a n s m p
  | 0, _, _, p, hp => by
    have : Phi a d (fun i => (p i : ℝ)) (0 : ℕ) ≤ 0 := sum_nonpos fun i _ => (phi_least (ha i) (hd i) (by exact_mod_cast hp i) (by simp) le_rfl).trans (by simp)
    rw [lose, ENNReal.ofReal_eq_zero.2 this]
  | n + 1, s, m, p, hp => by
    have hp' : ∀ i, 0 < (p + s.1) i := fun i => (hp i).trans_le (le_add_of_nonneg_right zero_le)
    have pr : ∀ i, (0 : ℝ) < p i := fun i => by exact_mod_cast hp i
    have pr' : ∀ i, (0 : ℝ) < (p + s.1) i := fun i => by exact_mod_cast hp' i
    have P0 : 0 ≤ Phi a d (fun i => ((p + s.1) i : ℝ)) n := sum_nonneg fun i _ => phi_nonneg (ha i) (hd i) (pr' i) (Nat.cast_nonneg n)
    have o0 : 0 ≤ ∑ i, a i * (s.1 i : ℝ) + lies d fun i => p i := add_nonneg (sum_nonneg fun i _ => mul_nonneg (ha i).le (s.1 i).2) (sum_nonneg fun i _ => div_nonneg (hd i) (pr i).le)
    have key : Phi a d (fun i => p i) (n + 1 : ℕ) ≤ ∑ i, a i * (s.1 i : ℝ) + (lies d fun i => p i) + Phi a d (fun i => ((p + s.1) i : ℝ)) n := by
      rw [lies, Phi, Phi, ← sum_add_distrib, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      set P := upto (a i) (d i) ((p + s.1) i) n with hP
      have g : ((p + s.1) i : ℝ) ≤ P := le_max_left _ _
      have g' : (p i : ℝ) + s.1 i ≤ P := by simpa using g
      have s0 : (0 : ℝ) ≤ s.1 i := (s.1 i).2
      have := phi_least (ha i) (hd i) (pr i) (M := (n + 1 : ℕ)) (by positivity) (x := P) (by linarith)
      refine this.trans ?_
      have h1 : d i / P ≤ d i / p i := div_le_div_of_nonneg_left (hd i) (pr i) (by linarith)
      rw [phi, ← hP]; push_cast; rw [add_mul, one_mul, add_div]; simp only [Pi.add_apply, NNReal.coe_add]; linarith
    rw [lose, square_open]
    calc _ ≤ ENNReal.ofReal (∑ i, a i * (s.1 i : ℝ) + lies d fun i => p i) + ENNReal.ofReal (Phi a d (fun i => ((p + s.1) i : ℝ)) n) := by rw [← ENNReal.ofReal_add o0 P0]; exact ENNReal.ofReal_le_ofReal key
      _ = _ + ∫⁻ _, ENNReal.ofReal (Phi a d (fun i => ((p + s.1) i : ℝ)) n) ∂law m (mv p s.1) := by rw [lintegral_const, measure_univ, mul_one]
      _ ≤ _ := add_le_add_right (lintegral_mono fun y => whole_floor ha hd n (s.2 y) y hp') _

lemma morning (ha : ∀ i, 0 < a i) {N : ℕ} (hN : 0 < N) (s : Plan ι N) (m : ι → ℝ) (p : ι → ℝ≥0) : ENNReal.ofReal (lies d fun i => p i) ≤ lose (square d) a N s m p := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  rw [lose, square_open]
  exact (ENNReal.ofReal_le_ofReal (le_add_of_nonneg_left (sum_nonneg fun i _ => mul_nonneg (ha i).le (s.1 i).2))).trans le_self_add

variable {t : ℕ → ι → ℝ} {T : ℕ → Finset ι}

/-- **The line with `k` directions held, beside any agent with the whole record.** -/
theorem beside_any (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (h : Few k a d (fun i => p i) t T) {S : Finset ι} (hS : S.card ≤ k) {N : ℕ} (hN : 0 < N) (s : Plan ι N) (m : ι → ℝ) :
    ENNReal.ofReal (costs a d (fun i => p i) t T N) ≤ 6 * lose (square d) a N s m p + ENNReal.ofReal (2 * N * ∑ i ∈ Sᶜ, d i / p i) := by
  have pr : ∀ i, (0 : ℝ) < p i := fun i => by exact_mod_cast hp i
  have o0 : 0 ≤ lies d fun i => (p i : ℝ) := sum_nonneg fun i _ => div_nonneg (hd i) (pr i).le
  have P0 : 0 ≤ Phi a d (fun i => (p i : ℝ)) N := sum_nonneg fun i _ => phi_nonneg (ha i) (hd i) (pr i) (Nat.cast_nonneg N)
  have t0 : 0 ≤ 2 * N * ∑ i ∈ Sᶜ, d i / (p i : ℝ) := mul_nonneg (by positivity) (sum_nonneg fun i _ => div_nonneg (hd i) (pr i).le)
  refine (ENNReal.ofReal_le_ofReal (held ha hd pr h hS N)).trans ?_
  rw [ENNReal.ofReal_add (by positivity) t0, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_mul (p := 4) (by norm_num)]
  gcongr
  calc _ ≤ ENNReal.ofReal 2 * lose (square d) a N s m p + ENNReal.ofReal 4 * lose (square d) a N s m p := by
        gcongr
        · exact morning ha hN s m p
        · exact whole_floor ha hd N s m hp
    _ = _ := by rw [← add_mul, ← ENNReal.ofReal_add (by norm_num) (by norm_num)]; norm_num

/-- **`k` directions are enough** if in the others nothing is worth asking for in the whole life. Then it loses at most `8` times what ANY agent with the whole record loses. -/
theorem few_enough (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (h : Few k a d (fun i => p i) t T) {S : Finset ι} (hS : S.card ≤ k) {N : ℕ} (hN : 0 < N) (hf : ∀ i ∉ S, N * d i ≤ a i * (p i : ℝ) ^ 2) (s : Plan ι N) (m : ι → ℝ) :
    ENNReal.ofReal (costs a d (fun i => p i) t T N) ≤ 8 * lose (square d) a N s m p := by
  refine (beside_any ha hd hp h hS hN s m).trans ?_
  have := few ha hd (fun i => (by exact_mod_cast hp i : (0 : ℝ) < p i)) N hf
  calc _ ≤ 6 * lose (square d) a N s m p + ENNReal.ofReal (2 * Phi a d (fun i => p i) N) := by
        exact add_le_add_right (ENNReal.ofReal_le_ofReal (by linarith)) _
    _ ≤ 6 * lose (square d) a N s m p + 2 * lose (square d) a N s m p := by
      rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]; gcongr; exact whole_floor ha hd N s m hp
    _ = _ := by rw [← add_mul]; norm_num

/-- What one who asks once to the right size and holds all of it loses. -/
theorem lump (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (n : ℕ) (m : ι → ℝ) : ∃ s : Plan ι (n + 1), lose (square d) a (n + 1) s m p ≤ ENNReal.ofReal ((lies d fun i => p i) + Phi a d (fun i => p i) (n + 1 : ℕ)) := by
  let rest : ∀ n, Plan ι n := fun n => Nat.rec PUnit.unit (fun _ s => (0, fun _ => s)) n
  have r : ∀ n (y : ι → ℝ) (q : ι → ℝ≥0), lose (square d) a n (rest n) y q = n * ENNReal.ofReal (lies d fun i => q i) := fun n => by
    induction n with
    | zero => intro y q; simp [lose]
    | succ n ih =>
      intro y q
      have := ByDirection.asks_none (f := square d) a (rest (n + 1)) rfl y q
      rw [this, square_open, show (rest (n + 1)).2 y = rest n from rfl, ih]; push_cast; ring
  have pr : ∀ i, (0 : ℝ) < p i := fun i => by exact_mod_cast hp i
  let P : ι → ℝ := fun i => upto (a i) (d i) (p i) (n + 1 : ℕ)
  have P1 : ∀ i, (p i : ℝ) ≤ P i := fun i => le_max_left _ _
  let u : ι → ℝ≥0 := fun i => (P i - p i).toNNReal
  have uc : ∀ i, (u i : ℝ) = P i - p i := fun i => Real.coe_toNNReal _ (sub_nonneg.2 (P1 i))
  refine ⟨(u, fun _ => rest n), ?_⟩
  have o0 : 0 ≤ lies d P := sum_nonneg fun i _ => div_nonneg (hd i) ((pr i).trans_le (P1 i)).le
  have o1 : 0 ≤ lies d fun i => (p i : ℝ) := sum_nonneg fun i _ => div_nonneg (hd i) (pr i).le
  have pc : (fun i => ((p + u) i : ℝ)) = P := funext fun i => by simp [uc]
  simp only [lose, r, pc]
  rw [lintegral_const, measure_univ, mul_one, square_open, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  have a0 : 0 ≤ ∑ i, a i * (u i : ℝ) + lies d fun i => (p i : ℝ) := add_nonneg (sum_nonneg fun i _ => mul_nonneg (ha i).le (u i).2) o1
  rw [← ENNReal.ofReal_add a0 (mul_nonneg (Nat.cast_nonneg n) o0)]
  refine ENNReal.ofReal_le_ofReal ?_
  have : Phi a d (fun i => p i) (n + 1 : ℕ) = ∑ i, a i * (u i : ℝ) + (n + 1 : ℕ) * lies d P := by
    rw [Phi, lies, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [phi, uc, mul_div_assoc]
  rw [this]; push_cast; linarith

/-- Shares of at most one, `k` in all, take no more off than the best `k` do. -/
lemma top_k {s r : ι → ℝ} (s0 : ∀ i, 0 ≤ s i) (r0 : ∀ i, 0 ≤ r i) (r1 : ∀ i, r i ≤ 1) (rk : ∑ i, r i ≤ k) : ∃ S : Finset ι, S.card ≤ k ∧ ∑ i ∈ Sᶜ, s i ≤ ∑ i, s i * (1 - r i) := by
  obtain ⟨S, hS, hm⟩ := exists_max_image (univ.filter fun S : Finset ι => S.card ≤ k) (fun S => ∑ i ∈ S, s i) ⟨∅, by simp⟩
  have Sk := (mem_filter.1 hS).2
  refine ⟨S, Sk, ?_⟩
  have max : ∀ S' : Finset ι, S'.card ≤ k → ∑ i ∈ S', s i ≤ ∑ i ∈ S, s i := fun S' h => hm S' (mem_filter.2 ⟨mem_univ _, h⟩)
  rw [← sum_add_sum_compl S (fun i => s i * (1 - r i))]
  have in0 : 0 ≤ ∑ i ∈ S, s i * (1 - r i) := sum_nonneg fun i _ => mul_nonneg (s0 i) (by linarith [r1 i])
  rcases lt_or_ge S.card k with c | c
  · have z : ∀ j ∈ Sᶜ, s j = 0 := fun j hj => by
      have := max (insert j S) ((card_insert_le _ _).trans c)
      rw [sum_insert (mem_compl.1 hj)] at this; linarith [s0 j]
    rw [sum_eq_zero z]; exact add_nonneg in0 (sum_nonneg fun i _ => mul_nonneg (s0 i) (by linarith [r1 i]))
  · have ck : S.card = k := le_antisymm Sk c
    have swap : ∀ i ∈ S, ∀ j ∈ Sᶜ, s j ≤ s i := fun i hi j hj => by
      have nj : j ∉ S.erase i := fun h => mem_compl.1 hj (mem_of_mem_erase h)
      have := max (insert j (S.erase i)) (by rw [card_insert_of_notMem nj, card_erase_add_one hi]; exact Sk)
      rw [sum_insert nj, ← add_sum_erase S s hi] at this; linarith
    obtain ⟨θ, h1, h2, θ0⟩ : ∃ θ, (∀ i ∈ S, θ ≤ s i) ∧ (∀ j ∈ Sᶜ, s j ≤ θ) ∧ 0 ≤ θ := by
      rcases Sᶜ.eq_empty_or_nonempty with e | ⟨j, hj⟩
      · exact ⟨0, fun i _ => s0 i, fun j hj => by simp [e] at hj, le_rfl⟩
      · obtain ⟨j, hj, hm⟩ := exists_max_image Sᶜ s ⟨j, hj⟩
        exact ⟨s j, fun i hi => swap i hi j hj, hm, s0 j⟩
    have tot : ∑ i ∈ S, r i + ∑ i ∈ Sᶜ, r i ≤ k := by rw [sum_add_sum_compl]; exact rk
    have a1 : ∑ i ∈ Sᶜ, s i * r i ≤ θ * ∑ i ∈ Sᶜ, r i := by rw [mul_sum]; exact sum_le_sum fun i hi => mul_le_mul_of_nonneg_right (h2 i hi) (r0 i)
    have a2 : θ * ∑ i ∈ S, (1 - r i) ≤ ∑ i ∈ S, s i * (1 - r i) := by rw [mul_sum]; exact sum_le_sum fun i hi => mul_le_mul_of_nonneg_right (h1 i hi) (by linarith [r1 i])
    have a3 : ∑ i ∈ S, (1 - r i) = k - ∑ i ∈ S, r i := by rw [sum_sub_distrib]; simp [ck]
    have a4 : ∑ i ∈ Sᶜ, s i * (1 - r i) = ∑ i ∈ Sᶜ, s i - ∑ i ∈ Sᶜ, s i * r i := by rw [← sum_sub_distrib]; exact sum_congr rfl fun _ _ => by ring
    have := mul_le_mul_of_nonneg_left (by rw [a3]; linarith : ∑ i ∈ Sᶜ, r i ≤ ∑ i ∈ S, (1 - r i)) θ0
    linarith

/-- **What any memory read in `k` directions loses at least in an episode**: all that lies open at the start outside some `k` of the directions, by the weights. `z` is what is to be known, less its mean at the start; its parts hang together in no way and have the widths `v`. `c` is the memory: any `k` numbers, however written, by whatever the agent did and was told. Only how it is read, along `b j`, is fixed beforehand. -/
theorem k_numbers {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} (hd : ∀ i, 0 ≤ d i) {v : ι → ℝ} (z : Ω → ι → ℝ) (zi : ∀ i j, Integrable (fun ω => z ω i * z ω j) P) (zv : ∀ i j, ∫ ω, z ω i * z ω j ∂P = if i = j then v i else 0)
    (b : Fin k → ι → ℝ) (c : Ω → Fin k → ℝ) : ∃ S : Finset ι, S.card ≤ k ∧ ENNReal.ofReal (∑ i ∈ Sᶜ, d i * v i) ≤ ∫⁻ ω, ENNReal.ofReal (∑ i, d i * (z ω i - ∑ j, c ω j * b j i) ^ 2) ∂P := by
  let E := EuclideanSpace ℝ ι
  let B : Fin k → E := fun j => WithLp.toLp 2 fun i => √(d i) * b j i
  let V : Submodule ℝ E := Submodule.span ℝ (Set.range B)
  have Vk : Module.finrank ℝ V ≤ k := by have := finrank_range_le_card (R := ℝ) B; rwa [Fintype.card_fin] at this
  let e := stdOrthonormalBasis ℝ V
  let g : Fin (Module.finrank ℝ V) → E := fun j => (e j : E)
  have go : Orthonormal ℝ g := e.orthonormal.comp_linearIsometry V.subtypeₗᵢ
  have gn : ∀ j, ∑ i, g j i ^ 2 = 1 := fun j => by
    have := go.1 j; rw [EuclideanSpace.norm_eq, Real.sqrt_eq_one] at this; simpa using this
  let r : ι → ℝ := fun i => ∑ j, g j i ^ 2
  have r0 : ∀ i, 0 ≤ r i := fun i => sum_nonneg fun _ _ => sq_nonneg _
  have r1 : ∀ i, r i ≤ 1 := fun i => by
    have := go.sum_inner_products_le (EuclideanSpace.single i (1 : ℝ)) (s := univ)
    simpa [r, EuclideanSpace.inner_single_right] using this
  have rk : ∑ i, r i ≤ k := by
    simp only [r]; rw [sum_comm]; simp only [gn]; simpa using (by exact_mod_cast Vk : (Module.finrank ℝ V : ℝ) ≤ k)
  have v0 : ∀ i, 0 ≤ v i := fun i => by have := zv i i; rw [ite_eq_left rfl] at this; rw [← this]; exact integral_nonneg fun ω => mul_self_nonneg _
  obtain ⟨S, Sk, hS⟩ := top_k (s := fun i => d i * v i) (fun i => mul_nonneg (hd i) (v0 i)) r0 r1 rk
  refine ⟨S, Sk, (ENNReal.ofReal_le_ofReal hS).trans ?_⟩
  -- the least any reading in these directions leaves
  let q : Ω → ℝ := fun ω => ∑ i, d i * (z ω i * z ω i) - ∑ j, ∑ i, ∑ l, (g j i * √(d i)) * (g j l * √(d l)) * (z ω i * z ω l)
  have low : ∀ ω, q ω ≤ ∑ i, d i * (z ω i - ∑ j, c ω j * b j i) ^ 2 := fun ω => by
    let x : E := WithLp.toLp 2 fun i => √(d i) * z ω i
    let y : V := ⟨∑ j, c ω j • B j, V.sum_mem fun j _ => V.smul_mem _ (Submodule.subset_span ⟨j, rfl⟩)⟩
    have n1 : ∑ i, d i * (z ω i - ∑ j, c ω j * b j i) ^ 2 = ‖x - y‖ ^ 2 := by
      rw [EuclideanSpace.real_norm_sq_eq]
      refine sum_congr rfl fun i _ => ?_
      have : (x - (y : E)) i = √(d i) * (z ω i - ∑ j, c ω j * b j i) := by
        have h : ((y : E)) i = ∑ j, c ω j * (√(d i) * b j i) := by
          have := map_sum (EuclideanSpace.proj (𝕜 := ℝ) i : E →L[ℝ] ℝ) (fun j => c ω j • B j) univ
          exact this
        rw [PiLp.sub_apply, h, mul_sub, mul_sum]
        congr 1; exact sum_congr rfl fun j _ => mul_left_comm _ _ _
      rw [this, mul_pow, Real.sq_sqrt (hd i)]
    have ip : ∀ j, inner ℝ (g j) x = ∑ i, g j i * √(d i) * z ω i := fun j => by
      rw [PiLp.inner_apply]; exact sum_congr rfl fun i _ => by simp [x]; ring
    have n2 : q ω = ‖x‖ ^ 2 - ∑ j, inner ℝ (g j) x ^ 2 := by
      rw [EuclideanSpace.real_norm_sq_eq]
      simp only [q]
      congr 1
      · exact sum_congr rfl fun i _ => by rw [show x i = √(d i) * z ω i from rfl, mul_pow, Real.sq_sqrt (hd i)]; ring
      · refine sum_congr rfl fun j _ => ?_
        rw [ip, sq, sum_mul_sum]; exact sum_congr rfl fun i _ => sum_congr rfl fun l _ => by ring
    have y1 : (y : E) = ∑ j, e.repr y j • g j := by
      have := congrArg (Submodule.subtype V) (e.sum_repr y); simpa [g] using this.symm
    have y2 : ‖(y : E)‖ ^ 2 = ∑ j, e.repr y j ^ 2 := by
      have : ‖(y : E)‖ = ‖e.repr y‖ := by rw [LinearIsometryEquiv.norm_map]; rfl
      rw [this, EuclideanSpace.real_norm_sq_eq]
    have xy : inner ℝ x (y : E) = ∑ j, e.repr y j * inner ℝ (g j) x := by
      rw [y1, inner_sum]; exact sum_congr rfl fun j _ => by rw [real_inner_smul_right, real_inner_comm]
    rw [n1, n2, norm_sub_sq_real, xy, y2]
    have : 0 ≤ ∑ j, (inner ℝ (g j) x - e.repr y j) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    have e' : ∑ j, (inner ℝ (g j) x - e.repr y j) ^ 2 = ∑ j, inner ℝ (g j) x ^ 2 - 2 * ∑ j, e.repr y j * inner ℝ (g j) x + ∑ j, e.repr y j ^ 2 := by
      rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact sum_congr rfl fun _ _ => by ring
    linarith
  have i1 : Integrable (fun ω => ∑ i, d i * (z ω i * z ω i)) P := integrable_finsetSum _ fun i _ => (zi i i).const_mul _
  have i2 : Integrable (fun ω => ∑ j, ∑ i, ∑ l, (g j i * √(d i)) * (g j l * √(d l)) * (z ω i * z ω l)) P := integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun l _ => (zi i l).const_mul _
  have mean : ∫ ω, q ω ∂P = ∑ i, d i * v i * (1 - r i) := by
    simp only [q]
    rw [integral_sub i1 i2, integral_finsetSum _ fun i _ => (zi i i).const_mul _, integral_finsetSum _ fun j _ => integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun l _ => (zi i l).const_mul _]
    have : ∀ j, ∫ ω, ∑ i, ∑ l, (g j i * √(d i)) * (g j l * √(d l)) * (z ω i * z ω l) ∂P = ∑ i, d i * v i * g j i ^ 2 := fun j => by
      rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun l _ => (zi i l).const_mul _]
      refine sum_congr rfl fun i _ => ?_
      rw [integral_finsetSum _ fun l _ => (zi i l).const_mul _]
      simp only [integral_const_mul, zv, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
      nth_rw 3 [← Real.mul_self_sqrt (hd i)]; ring
    simp only [this, integral_const_mul, zv, ite_true]
    rw [sum_comm, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by simp only [r]; rw [← mul_sum]; ring
  rw [← mean]
  calc ENNReal.ofReal (∫ ω, q ω ∂P) ≤ ∫⁻ ω, ENNReal.ofReal (q ω) ∂P := by
        rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part (f := q) (i1.sub i2)]
        exact (ENNReal.ofReal_le_ofReal (sub_le_self _ ENNReal.toReal_nonneg)).trans ENNReal.ofReal_toReal_le
    _ ≤ _ := lintegral_mono fun ω => ENNReal.ofReal_le_ofReal (low ω)

/-- **The line with `k` directions held is within `8` of whatever has both floors**: the best agent's with the whole record, and `N` times what a memory of `k` numbers must leave open. -/
theorem for_its_size (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 ≤ d i) {p : ι → ℝ} (hp : ∀ i, 0 < p i) (h : Few k a d p t T) {N : ℕ} {X : ℝ} (x1 : lies d p ≤ X) (x2 : Phi a d p N ≤ X) {S : Finset ι} (hS : S.card ≤ k) (x3 : N * ∑ i ∈ Sᶜ, d i / p i ≤ X) : costs a d p t T N ≤ 8 * X := by
  linarith [held ha hd hp h hS N]

/-- **Where no small memory does**: `n` directions all alike. Read in `k` directions, however written, a memory leaves `n - k` open in every episode, so `N (n - k)` in a life. With the whole record one loses at most `n (1 + 2 √N)`. -/
theorem all_alike (n : ℕ) (m : ι → ℝ) : (∃ s : Plan ι (n + 1), lose (square 1) 1 (n + 1) s m 1 ≤ ENNReal.ofReal (Fintype.card ι * (1 + 2 * √((n + 1 : ℕ) : ℝ)))) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (z : Ω → ι → ℝ), (∀ i j, Integrable (fun ω => z ω i * z ω j) P) → (∀ i j, ∫ ω, z ω i * z ω j ∂P = if i = j then 1 else 0) → ∀ (b : Fin k → ι → ℝ) (c : Ω → Fin k → ℝ),
      ENNReal.ofReal (Fintype.card ι - k) ≤ ∫⁻ ω, ENNReal.ofReal (∑ i, (1 : ι → ℝ) i * (z ω i - ∑ j, c ω j * b j i) ^ 2) ∂P := by
  constructor
  · obtain ⟨s, hs⟩ := lump (a := (1 : ι → ℝ)) (d := 1) (fun _ => one_pos) (fun _ => zero_le_one) (p := 1) (fun _ => one_pos) n m
    refine ⟨s, hs.trans (ENNReal.ofReal_le_ofReal ?_)⟩
    have : phi 1 1 1 ((n + 1 : ℕ) : ℝ) ≤ 2 * √((n + 1 : ℕ) : ℝ) := by
      have o : (1 : ℝ) ≤ √((n + 1 : ℕ) : ℝ) := Real.one_le_sqrt.2 (by push_cast; linarith [Nat.cast_nonneg (α := ℝ) n])
      refine (phi_least one_pos zero_le_one one_pos (by positivity) o).trans ?_
      rw [mul_one, Real.div_sqrt]; linarith
    simp only [lies, Phi, Pi.one_apply, NNReal.coe_one, div_one, sum_const, card_univ, nsmul_eq_mul, mul_one]
    have := mul_le_mul_of_nonneg_left this (Nat.cast_nonneg (α := ℝ) (Fintype.card ι)); linarith
  · intro Ω _ P z zi zv b c
    obtain ⟨S, Sk, h⟩ := k_numbers (d := (1 : ι → ℝ)) (v := 1) (fun _ => zero_le_one) z zi (by simpa using zv) b c
    refine (ENNReal.ofReal_le_ofReal ?_).trans h
    have : (S.card : ℝ) + (Sᶜ.card : ℝ) = Fintype.card ι := by exact_mod_cast card_add_card_compl S
    have : (S.card : ℝ) ≤ k := by exact_mod_cast Sk
    simp only [Pi.one_apply, mul_one, sum_const, nsmul_eq_mul]; linarith
end Rivals
end OneLineMemory
end Bamdp

#print axioms Bamdp.OneLineMemory.twice
#print axioms Bamdp.OneLineMemory.line_exists
#print axioms Bamdp.OneLineMemory.no_worse
#print axioms Bamdp.OneLineMemory.near
#print axioms Bamdp.OneLineMemory.share_free
#print axioms Bamdp.OneLineMemory.faded
#print axioms Bamdp.OneLineMemory.holds
#print axioms Bamdp.OneLineMemory.wiped
#print axioms Bamdp.OneLineMemory.held
#print axioms Bamdp.OneLineMemory.held_exists
#print axioms Bamdp.OneLineMemory.whole_floor
#print axioms Bamdp.OneLineMemory.beside_any
#print axioms Bamdp.OneLineMemory.few_enough
#print axioms Bamdp.OneLineMemory.lump
#print axioms Bamdp.OneLineMemory.k_numbers
#print axioms Bamdp.OneLineMemory.for_its_size
#print axioms Bamdp.OneLineMemory.all_alike
