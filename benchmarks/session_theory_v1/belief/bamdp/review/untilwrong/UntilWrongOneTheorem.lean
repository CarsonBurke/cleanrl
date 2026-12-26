import BamdpOneTheorem
import UntilWrongOneEquation

/-!
# A reading of `BamdpOneTheorem`
The theorems are true as written. What follows is what is really asked, what of it is needed, and where the words say more than the theorems.

**The told numbers drop out** (`tells_iff`). Where nothing is off, there are numbers that hold to `θ` and `K`, with the agent going by the least of them, exactly if the way it takes makes good by the true falls: `θ · cost - K · fall` of what is taken is no more than `θ · (cost - fall)` of the best. The numbers may be the same for all ways. So `Holds` isn't the result in other words, as it speaks of each episode and the result of the sum. But it is a condition on what is done, given the true critic, and not on how a critic is fitted; a way told too low isn't free either, as it is then the one taken.

**The price `K / θ` is needed** (`price`), for any `0 < θ ≤ K` and every `N`: one hidden coin, a state that can hold it, nothing off, and the agent loses just `K / θ` times what the best on the same states does.

**The log is lost in a body too** (`log_in_a_body`), its world not known, from a blank start, all writes allowed. Whoever holds all it is shown and goes by any solution of the equation loses `log (N + 1) / 32` or more, and another `4` at most in all. Faults of kind `j` show themselves with the chance `1 / 2 ^ j` and are as rare as that, so at every age what isn't known, times the age, is the same small number, and to have it looked at never seems worth its price. It is an order and no size: by the sum itself the waiting loses 2.0, 2.8, 3.7 in 10², 10³, 10⁴ episodes. That both factors are lost at once in one body isn't shown.

**A blank start isn't all that is asked** (`filled`). `one_theorem` and `beside_any` also ask that a write may do as from the blank state (`asIf s₀ g ∈ G`). Without it they are false: a memory of one bit that is full once it is written is filled in the first episode, by every agent that goes by any solution, and `1` is lost in each episode for ever; another on the same memory loses `200` in all.

Not here: that a state small in number is enough in any new body; how the true falls are found, or a told one checked against them.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneTheorem
open OneLineMemory OneEquation
namespace Checks

/-! ## What `Tells` asks -/

section Asks
variable {P : Type*} {A : P → Type*} {Q : Play P A} {f : P → ℝ≥0∞} {now : ℝ≥0∞} {θ K : ℝ≥0} {p : P} {a : A p}

/-- **The told numbers drop out.** There are numbers the agent goes by the least of, and which hold to `θ` and `K` with nothing off, exactly where the way it TAKES makes good, by the true falls, what the best way does: `θ · cost - K · fall` of the way taken no more than `θ · (cost - fall)` of the best. The numbers may then even be the same for every way. So the condition is on the ways taken, step by step, and a critic is only one means to it. -/
theorem tells_iff (hn : now ≠ ⊤) : (∃ T : A p → ℝ≥0∞, Tells Q f now θ K 0 p T a ∧ ∀ x, T a ≤ T x) ↔
    ∃ x, (∀ y, comes Q f p x ≤ comes Q f p y) ∧ (θ * Q.cost p a + K * f (Q.next p a)) + θ * now ≤ K * now + θ * comes Q f p x := by
  constructor
  · rintro ⟨T, ⟨C, x, h1, h2, h3⟩, h4⟩
    simp only [mul_zero, add_zero] at h1 h2 h3
    refine ⟨x, h1, (ENNReal.add_le_add_iff_left (ENNReal.coe_ne_top (r := C))).1 ?_⟩
    calc _ = (C + (θ * Q.cost p a + K * f (Q.next p a))) + θ * now := by ring
      _ ≤ (T x + K * now) + θ * now := add_le_add (h3.trans (add_le_add (h4 x) le_rfl)) le_rfl
      _ = (T x + θ * now) + K * now := by ring
      _ ≤ (C + θ * comes Q f p x) + K * now := by gcongr
      _ = _ := by ring
  · rintro ⟨x, h1, h2⟩
    have tn : (θ : ℝ≥0∞) * now ≠ ⊤ := ENNReal.mul_ne_top ENNReal.coe_ne_top hn
    rcases le_total ((θ : ℝ≥0∞) * comes Q f p x) (θ * now) with h | h
    · have tc := ne_top_of_le_ne_top tn h
      refine ⟨fun _ => 0, ⟨(θ * now - θ * comes Q f p x).toNNReal, x, by simpa using h1, ?_, ?_⟩, fun _ => le_rfl⟩ <;>
        rw [ENNReal.coe_toNNReal (ne_top_of_le_ne_top tn tsub_le_self), mul_zero, add_zero, zero_add]
      · rw [tsub_add_cancel_of_le h]
      · refine (ENNReal.add_le_add_iff_right tc).1 ?_
        calc _ = (θ * now - θ * comes Q f p x + θ * comes Q f p x) + (θ * Q.cost p a + K * f (Q.next p a)) := by ring
          _ ≤ _ := by rw [tsub_add_cancel_of_le h, add_comm]; exact h2
    · refine ⟨fun _ => θ * comes Q f p x - θ * now, ⟨0, x, by simpa using h1, ?_, ?_⟩, fun _ => le_rfl⟩ <;>
        rw [mul_zero, add_zero, ENNReal.coe_zero, zero_add]
      · rw [tsub_add_cancel_of_le h]
      · refine (ENNReal.add_le_add_iff_right tn).1 (h2.trans (le_of_eq ?_))
        rw [add_right_comm, tsub_add_cancel_of_le h, add_comm]
end Asks

/-! ## The price `K / θ` is paid -/

section Price
local instance : MeasurableSpace (Option Bool) := ⊤
local instance : DiscreteMeasurableSpace (Option Bool) := ⟨fun _ => trivial⟩

/-- A coin lies one way for the whole life. An episode guesses it, plainly, and loses `1` if wrong; or dearly, and loses `r` whatever it guesses. It is shown either way. -/
noncomputable def shop (r : ℝ≥0) : Body Bool (Bool × Bool) Bool where
  lack x := if x.2.2 = true then r else if x.2.1 = x.1 then 0 else 1
  meas := Measurable.of_discrete
  see := Kernel.deterministic Prod.fst measurable_fst
  one := inferInstance

local instance (s : Option Bool) : IsProbabilityMeasure (blank OneLineMemory.even s) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

lemma lint_blank (s : Option Bool) (F : Bool × Option Bool → ℝ≥0∞) : ∫⁻ x, F x ∂blank OneLineMemory.even s = 2⁻¹ * F (true, s) + 2⁻¹ * F (false, s) := by
  rw [blank, lintegral_map Measurable.of_discrete (by fun_prop), OneLineMemory.even]; simp

/-- To hold what was shown. -/
def note : Rule (Option Bool × Bool) (Option Bool) := ⟨fun x => some x.2, Measurable.of_discrete⟩

/-- The first guess, dear or not; from then on the plain guess of what is held. -/
def buys (dear : Bool) (m : ℕ) : Rule (Option Bool) (Bool × Bool) × (Set.univ : Set (Rule (Option Bool × Bool) (Option Bool))) :=
  if m = 0 then (⟨fun _ => (true, dear), measurable_const⟩, ⟨note, trivial⟩) else (⟨fun s => (s.getD true, false), Measurable.of_discrete⟩, ⟨keep, trivial⟩)

/-- The coin and the state that holds it. -/
noncomputable def seen : Measure (Bool × Option Bool) := OneLineMemory.even.map fun w => (w, some w)
local instance : IsProbabilityMeasure seen := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
lemma lint_seen (F : Bool × Option Bool → ℝ≥0∞) : ∫⁻ x, F x ∂seen = 2⁻¹ * F (true, some true) + 2⁻¹ * F (false, some false) := by
  rw [seen, lintegral_map Measurable.of_discrete (by fun_prop), OneLineMemory.even]; simp

variable {r : ℝ≥0}

lemma to_seen (s : Option Bool) (u : Rule (Option Bool) (Bool × Bool)) : left (told (shop r) (blank OneLineMemory.even s) u) note = seen := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  rw [lint_left _ _ hF]
  refine (lint_told _ u (F := fun x : Bool × (Option Bool × Bool) => F (x.1, note.1 x.2)) Measurable.of_discrete).trans ?_
  rw [lint_blank, lint_seen]
  simp [shop, note, Kernel.deterministic_apply]

lemma buys_law (dear : Bool) (m : ℕ) : law (shop r) (blank OneLineMemory.even none) (buys dear) (m + 1) = seen := by
  induction m with
  | zero => exact to_seen _ _
  | succ m ih => rw [law, lived, ← law, ih]; exact kept _ _

lemma seen_free (dear : Bool) (m : ℕ) : lacks (shop r) seen (buys dear (m + 1)).1 = 0 := by
  rw [lacks, lint_seen]; simp [shop, buys]

lemma seen_none {C : Says Bool (Option Bool)} (hC : Solves (shop r) Set.univ C) (m : ℕ) : C m seen = 0 := by
  have h : cert (shop r) seen = 0 := le_antisymm ((iInf_le _ _).trans (seen_free true 0).le) zero_le
  refine le_antisymm ((hC m _).trans_le ((min_le_left _ _).trans ?_)) zero_le
  rw [h, mul_zero]

lemma half_least (hr : 2⁻¹ ≤ r) (u : Rule (Option Bool) (Bool × Bool)) : 2⁻¹ ≤ lacks (shop r) (blank OneLineMemory.even none) u := by
  have hr' : (2⁻¹ : ℝ≥0∞) ≤ r := by have := ENNReal.coe_le_coe.2 hr; simpa using this
  rw [lacks, lint_blank]
  rcases h : u.1 none with ⟨g, d⟩
  cases d <;> cases g <;> simp [shop, ← add_mul, ENNReal.inv_two_add_inv_two, hr']

lemma buys_first (dear : Bool) : lacks (shop r) (blank OneLineMemory.even none) (buys dear 0).1 = if dear then (r : ℝ≥0∞) else 2⁻¹ := by
  rw [lacks, lint_blank]; cases dear <;> simp [shop, buys, ← add_mul, ENNReal.inv_two_add_inv_two]

lemma buys_loses (dear : Bool) (N : ℕ) : loss (shop r) (blank OneLineMemory.even none) (buys dear) (N + 1) = if dear then (r : ℝ≥0∞) else 2⁻¹ := by
  rw [loss, loses, sum_range_succ', sum_eq_zero fun m _ => (?_ : lacks (shop r) (law (shop r) (blank OneLineMemory.even none) (buys dear) (m + 1)) (buys dear (m + 1)).1 = 0), zero_add]
  · exact buys_first dear
  · rw [buys_law]; exact seen_free dear m

/-- Told numbers: nothing for what the agent does, `x` for all else. -/
noncomputable def toldOf (x : ℝ≥0∞) : Told (Bool × Bool) Bool (Option Bool) := fun m s u k => by
  classical exact if u = (buys true m).1.1 s ∧ k = (fun o => (buys true m).2.1.1 (s, o)) then 0 else x

/-- **The price `K / θ` can't be spared**, for any `0 < θ ≤ K`. In a body with one hidden coin and a state that can hold it, an agent goes by the least of its told numbers, they hold to `θ` and `K` with nothing off, at every `m`, and it loses `K / θ` times what the best on the same states loses, for every `N`. Where `θ < K` the way it takes is told strictly less than any other. -/
theorem price (θ0 : 0 < θ) (hK : θ ≤ K) {C : Says Bool (Option Bool)} (hC : Solves (shop (K / θ * 2⁻¹)) Set.univ C) :
    Picks (toldOf (K - θ : ℝ≥0)) θ (fun _ _ => 0) (buys true) ∧ (∀ m, Holds (shop (K / θ * 2⁻¹)) C θ K 0 (toldOf (K - θ : ℝ≥0)) (blank OneLineMemory.even none) (buys true) m m) ∧
    ∀ N, 0 < N → loss (shop (K / θ * 2⁻¹)) (blank OneLineMemory.even none) (buys true) N = (K / θ : ℝ≥0) * 2⁻¹ ∧ atBest (S := Option Bool) (shop (K / θ * 2⁻¹)) Set.univ N (blank OneLineMemory.even none) = 2⁻¹ := by
  have r2 : (2⁻¹ : ℝ≥0) ≤ K / θ * 2⁻¹ := le_mul_of_one_le_left' ((one_le_div θ0).2 hK)
  set r := K / θ * 2⁻¹ with hr
  have t0 : ∀ m s, toldOf (K - θ : ℝ≥0) m s ((buys true m).1.1 s) (fun o => (buys true m).2.1.1 (s, o)) = 0 := fun m s => by rw [toldOf]; exact ite_eq_left ⟨rfl, rfl⟩
  have ma : ∀ m ν, mean (toldOf (K - θ : ℝ≥0)) m ν (buys true m) = 0 := fun m (ν : Measure (Bool × Option Bool)) => by
    exact (lintegral_congr (μ := ν) (g := fun _ => 0) fun y => t0 m y.2).trans lintegral_zero
  have c0 : cert (shop r) (blank OneLineMemory.even none) = 2⁻¹ := le_antisymm ((iInf_le _ _).trans (buys_first false).le) (le_iInf (half_least r2))
  have C0 : C 0 (blank OneLineMemory.even none) = 2⁻¹ := by
    rw [hC 0, c0]
    refine le_antisymm ((min_le_left _ _).trans (by simp)) (le_min (by simp) (le_iInf fun x => (half_least r2 _).trans le_self_add))
  refine ⟨fun m s u g => (t0 m s).trans_le zero_le, fun m => ?_, fun N hN => ?_⟩
  · cases m with
    | zero =>
      have w : word (asPlay C) 0 (place (shop r) (blank OneLineMemory.even none) (fun m => (buys true m).1) (fun m => (buys true m).2.1) 0) = 1 + 2⁻¹ := by
        change (1 + _) * C 0 (blank OneLineMemory.even none) = _
        rw [C0, add_mul, one_mul]
        simp [ENNReal.mul_inv_cancel, add_comm]
      have nx : ∀ d, comes (states (shop r) Set.univ) (asPlay C (0 + 1)) (place (shop r) (blank OneLineMemory.even none) (fun m => (buys true m).1) (fun m => (buys true m).2.1) 0) (buys d 0) = if d then (r : ℝ≥0∞) else 2⁻¹ := fun d => by
        change lacks (shop r) (blank OneLineMemory.even none) (buys d 0).1 + C 1 (left (told (shop r) (blank OneLineMemory.even none) (buys d 0).1) note) = _
        simp only [to_seen, seen_none hC, add_zero, buys_first]
      refine ⟨K, buys false 0, fun y => ?_, ?_, ?_⟩
      · rw [nx, add_zero]; exact (half_least r2 y.1).trans le_self_add
      · rw [nx, w]
        have : mean (toldOf (K - θ : ℝ≥0)) 0 (law (shop r) (blank OneLineMemory.even none) (buys true) 0) (buys false 0) ≤ (K - θ : ℝ≥0) := by
          rw [mean]
          refine (lintegral_mono (g := fun _ => ((K - θ : ℝ≥0) : ℝ≥0∞)) fun y => ?_).trans (by rw [lintegral_const, measure_univ, mul_one])
          rw [toldOf]; split_ifs; exacts [zero_le, le_rfl]
        refine (add_le_add this le_rfl).trans (le_of_eq ?_)
        rw [mul_add, mul_one, ← add_assoc, ← ENNReal.coe_add, tsub_add_cancel_of_le hK]; simp
      · rw [ma, w]
        have e : (θ : ℝ≥0∞) * r = K * 2⁻¹ := by
          have : θ * r = K * 2⁻¹ := by rw [hr]; field_simp
          have h := congrArg ((↑) : ℝ≥0 → ℝ≥0∞) this
          push_cast at h; exact h
        have c1 : (states (shop r) Set.univ).cost (place (shop r) (blank OneLineMemory.even none) (fun m => (buys true m).1) (fun m => (buys true m).2.1) 0) (buys true 0) = r := buys_first true
        have c2 : asPlay C (0 + 1) ((states (shop r) Set.univ).next (place (shop r) (blank OneLineMemory.even none) (fun m => (buys true m).1) (fun m => (buys true m).2.1) 0) (buys true 0)) = 0 := by
          change C 1 (left (told (shop r) (blank OneLineMemory.even none) (buys true 0).1) note) = 0
          simp only [to_seen, seen_none hC]
        rw [c1, c2, e]; simp [mul_add]
    | succ m =>
      have pl : place (shop r) (blank OneLineMemory.even none) (fun m => (buys true m).1) (fun m => (buys true m).2.1) (m + 1) = ⟨seen, inferInstance⟩ := Subtype.ext (buys_law true m)
      have cz : ∀ k, asPlay C k ⟨seen, inferInstance⟩ = 0 := fun k => seen_none hC k
      have c1 : (states (shop r) Set.univ).cost ⟨seen, inferInstance⟩ (buys true (m + 1)) = 0 := seen_free true m
      have c2 : (states (shop r) Set.univ).next ⟨seen, inferInstance⟩ (buys true (m + 1)) = ⟨seen, inferInstance⟩ := Subtype.ext (kept _ _)
      refine ⟨0, buys true (m + 1), ?_, ?_, ?_⟩ <;> rw [pl]
      · intro y; rw [comes, c1, c2, cz]; simp
      · rw [ma, word, cz]; simp
      · rw [ma, word, cz, c1, c2, cz]; simp
  · obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
    refine ⟨(buys_loses true n).trans (by rw [hr]; push_cast; simp), le_antisymm ((none_under _ (buys false) _).trans (buys_loses false n).le) (le_iInf fun x => (half_least r2 x.1).trans le_self_add)⟩
end Price

/-! ## The log is lost in a body -/

section Fuse
local instance : MeasurableSpace (Option ℕ) := ⊤
local instance : DiscreteMeasurableSpace (Option ℕ) := ⟨fun _ => trivial⟩
local instance : MeasurableSpace (List Bool) := ⊤
local instance : DiscreteMeasurableSpace (List Bool) := ⟨fun _ => trivial⟩

/-- `1 / 2 ^ j`. -/
noncomputable def part (j : ℕ) : ℝ≥0 := (2⁻¹) ^ j
lemma part_one (j : ℕ) : part j ≤ 1 := pow_le_one₀ zero_le (by norm_num)

/-- What is shown by the usual way: a fault of the kind `j` shows itself with the chance `1 / 2 ^ j`. -/
noncomputable def sign : Option ℕ → Measure Bool
  | none => Measure.dirac false
  | some j => (part j : ℝ≥0∞) • Measure.dirac true + ((1 - part j : ℝ≥0) : ℝ≥0∞) • Measure.dirac false

instance (w : Option ℕ) : IsProbabilityMeasure (sign w) := ⟨by
  cases w with
  | none => simp [sign]
  | some j => simp only [sign, add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one]; exact_mod_cast add_tsub_cancel_of_le (part_one j)⟩

/-- What is hidden: no fault (`none`), or a fault of the kind `j`. The usual way (`0`) loses nothing without a fault and `1` in each episode with one. The other way (`1`) loses nothing with a fault and `4` without. To have it looked at (`2`) loses `4` and shows whether there is one. -/
noncomputable def fuse : Body (Option ℕ) (Fin 3) Bool where
  lack x := if x.2 = 0 then (if x.1 = none then 0 else 1) else if x.2 = 1 ∧ x.1 ≠ none then 0 else 4
  meas := Measurable.of_discrete
  see := Kernel.ofFunOfCountable fun x => if x.2 = 0 then sign x.1 else Measure.dirac x.1.isSome
  one := ⟨fun x => by change IsProbabilityMeasure (if x.2 = 0 then sign x.1 else Measure.dirac x.1.isSome); split_ifs <;> infer_instance⟩

lemma fuse_see (w : Option ℕ) (u : Fin 3) : fuse.see (w, u) = if u = 0 then sign w else Measure.dirac w.isSome := rfl

/-- No fault with the chance `1/2`; a fault of the kind `j` with the chance `1 / 2 ^ (j + 2)`. -/
noncomputable def odds : Measure (Option ℕ) := (2⁻¹ : ℝ≥0∞) • Measure.dirac none + Measure.sum fun j => ((part (j + 2) : ℝ≥0) : ℝ≥0∞) • Measure.dirac (some j)

lemma lint_odds (F : Option ℕ → ℝ≥0∞) : ∫⁻ w, F w ∂odds = 2⁻¹ * F none + ∑' j, (part (j + 2) : ℝ≥0∞) * F (some j) := by
  rw [odds, lintegral_add_measure, lintegral_smul_measure, lintegral_sum_measure]
  simp only [lintegral_smul_measure, lintegral_dirac, smul_eq_mul]

lemma part_sum : ∑' j, (part (j + 2) : ℝ≥0∞) = 2⁻¹ := by
  have e : ∀ j, (part (j + 2) : ℝ≥0∞) = 2⁻¹ ^ j * (2⁻¹ * 2⁻¹) := fun j => by
    have : ((2⁻¹ : ℝ≥0) : ℝ≥0∞) = 2⁻¹ := by simp
    rw [part, ENNReal.coe_pow, this, pow_add]; ring
  simp only [e]
  rw [ENNReal.tsum_mul_right, ENNReal.tsum_geometric, ENNReal.one_sub_inv_two, inv_inv, ← mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]

local instance : IsProbabilityMeasure odds := ⟨by
  have := lint_odds fun _ => 1
  rw [lintegral_one] at this
  rw [this]; simp only [mul_one, part_sum, ENNReal.inv_two_add_inv_two]⟩

local instance (s : List Bool) : IsProbabilityMeasure (blank odds s) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

/-- To hold all that was shown. -/
def push : Rule (List Bool × Bool) (List Bool) := ⟨fun x => x.2 :: x.1, Measurable.of_discrete⟩
/-- What is held after `m` episodes with nothing seen. -/
def quiet (m : ℕ) : List Bool := List.replicate m false

variable {ν : Measure (Option ℕ × List Bool)} {act : ℕ → Rule (List Bool) (Fin 3)}

lemma pushed [IsProbabilityMeasure ν] (u : Rule (List Bool) (Fin 3)) (E : Set (Option ℕ × List Bool)) :
    left (told fuse ν u) push E = ∫⁻ x, fuse.see (x.1, u.1 x.2) {o | (x.1, o :: x.2) ∈ E} ∂ν := by
  have mE : MeasurableSet E := MeasurableSet.of_discrete
  rw [← lintegral_indicator_one mE, lint_left _ _ (Measurable.of_discrete)]
  refine (lint_told ν u (F := fun x : Option ℕ × (List Bool × Bool) => E.indicator 1 (x.1, push.1 x.2)) Measurable.of_discrete).trans ?_
  refine lintegral_congr fun x => ?_
  rw [← lintegral_indicator_one (MeasurableSet.of_discrete)]; rfl

/-- The chance that an episode of the usual way shows nothing. -/
noncomputable def still : Option ℕ → ℝ≥0
  | none => 1
  | some j => 1 - part j

lemma sign_still (w) : sign w {false} = still w := by cases w <;> simp [sign, still]

/-- What is told of the law, where the usual way was taken as long as nothing was seen. -/
structure Waits (m : ℕ) (ν : Measure (Option ℕ × List Bool)) : Prop where
  at_ : ∀ w, ν {(w, quiet m)} = still w ^ m * odds {w}
  off : ν {x | x.1 = none ∧ x.2 ≠ quiet m} = 0

lemma waits_blank : Waits 0 (blank odds []) := by
  have e : ∀ E : Set (Option ℕ × List Bool), blank odds [] E = odds ((fun w => (w, [])) ⁻¹' E) := fun E => Measure.map_apply (by fun_prop) MeasurableSet.of_discrete
  refine ⟨fun w => ?_, ?_⟩
  · rw [e, pow_zero, one_mul]; congr 1; ext x; simp [quiet]
  · rw [e]; convert measure_empty (μ := odds); ext x; simp [quiet]

lemma waits_next [IsProbabilityMeasure ν] {m : ℕ} (h : Waits m ν) {u : Rule (List Bool) (Fin 3)} (hu : u.1 (quiet m) = 0) : Waits (m + 1) (left (told fuse ν u) push) := by
  refine ⟨fun w => ?_, ?_⟩
  · have e : ∀ x : Option ℕ × List Bool, fuse.see (x.1, u.1 x.2) {o | (x.1, o :: x.2) ∈ ({(w, quiet (m + 1))} : Set (Option ℕ × List Bool))} = ({(w, quiet m)} : Set (Option ℕ × List Bool)).indicator (fun _ => (still w : ℝ≥0∞)) x := fun ⟨w', s⟩ => by
      by_cases c : (w', s) = (w, quiet m)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj c
        rw [Set.indicator_of_mem rfl]
        have : {o | (w', o :: quiet m) ∈ ({(w', quiet (m + 1))} : Set (Option ℕ × List Bool))} = {false} := by ext o; simp [quiet, List.replicate_succ]
        change fuse.see (w', u.1 (quiet m)) _ = _
        rw [this, hu, fuse_see, ite_eq_left rfl, sign_still]
      · rw [Set.indicator_of_notMem c]
        refine (congrArg (fuse.see (w', u.1 s)) (Set.eq_empty_of_forall_notMem fun o ho => c ?_)).trans measure_empty
        have ho' : (w', o :: s) = (w, false :: quiet m) := ho
        simp only [Prod.mk.injEq, List.cons.injEq] at ho' ⊢
        exact ⟨ho'.1, ho'.2.2⟩
    rw [pushed]; simp only [e]
    rw [lintegral_indicator_const MeasurableSet.of_discrete, h.at_, pow_succ']; ring
  · rw [pushed]
    refine le_antisymm ((lintegral_mono (g := ({x | x.1 = none ∧ x.2 ≠ quiet m} : Set (Option ℕ × List Bool)).indicator 1) fun x => ?_).trans ?_) zero_le
    · rcases x with ⟨w, s⟩
      by_cases c : w = none ∧ s ≠ quiet m
      · rw [Set.indicator_of_mem (by exact c)]; exact prob_le_one
      · rw [Set.indicator_of_notMem (by exact c)]
        refine le_of_eq ?_
        by_cases n : w = none
        · obtain rfl : s = quiet m := by by_contra k; exact c ⟨n, k⟩
          subst n
          change fuse.see (none, u.1 (quiet m)) _ = 0
          rw [hu, fuse_see, ite_eq_left rfl, sign, Measure.dirac_apply' _ MeasurableSet.of_discrete]
          simp [quiet, List.replicate_succ]
        · exact (congrArg (fuse.see (w, u.1 s)) (Set.eq_empty_of_forall_notMem fun o (ho : w = none ∧ _) => n ho.1)).trans measure_empty
    · rw [lintegral_indicator_one MeasurableSet.of_discrete, h.off]

/-- What is lost after `m` episodes by who waits for the fault to show. -/
noncomputable def wait (m : ℕ) : ℝ≥0∞ := ∑' j, ((1 - part j : ℝ≥0) : ℝ≥0∞) ^ m * part (j + 2)

lemma odds_none : odds {none} = 2⁻¹ := by
  rw [← lintegral_indicator_one MeasurableSet.of_discrete, lint_odds]; simp
lemma odds_some (j : ℕ) : odds {some j} = part (j + 2) := by
  rw [← lintegral_indicator_one MeasurableSet.of_discrete, lint_odds, tsum_eq_single j]
  · simp
  · intro i hi; simp [hi]

/-- The law's worlds with a fault, where nothing was seen. -/
noncomputable def dark (m : ℕ) (x : Option ℕ × List Bool) : ℝ≥0∞ := ∑' j, ({(some j, quiet m)} : Set (Option ℕ × List Bool)).indicator 1 x
lemma lint_dark {m : ℕ} (h : Waits m ν) : ∫⁻ x, dark m x ∂ν = wait m := by
  simp only [dark]
  rw [lintegral_tsum fun _ => Measurable.of_discrete.aemeasurable, wait]
  refine tsum_congr fun j => ?_
  rw [lintegral_indicator_one MeasurableSet.of_discrete, h.at_, odds_some]; rfl
lemma dark_at (m j : ℕ) : dark m (some j, quiet m) = 1 := by
  rw [dark, tsum_eq_single j]
  · simp
  · intro i hi; simp [hi.symm]
lemma dark_none (m : ℕ) (s : List Bool) : dark m (none, s) = 0 := by simp [dark]
lemma dark_off {m : ℕ} (w : Option ℕ) {s : List Bool} (h : s ≠ quiet m) : dark m (w, s) = 0 := by simp [dark, h]

/-- To wait, and to turn once something was seen. -/
def waits (m : ℕ) : Rule (List Bool) (Fin 3) := ⟨fun s => if s = quiet m then 0 else 1, Measurable.of_discrete⟩

lemma waits_lacks {m : ℕ} (h : Waits m ν) : lacks fuse ν (waits m) ≤ wait m := by
  have e : ∀ x : Option ℕ × List Bool, fuse.lack (x.1, (waits m).1 x.2) ≤ dark m x + ({x | x.1 = none ∧ x.2 ≠ quiet m} : Set (Option ℕ × List Bool)).indicator (fun _ => 4) x := fun ⟨w, s⟩ => by
    by_cases c : s = quiet m
    · subst c
      cases w with
      | none => simp [fuse, waits]
      | some j => rw [dark_at]; simp [fuse, waits]
    · cases w with
      | none => rw [Set.indicator_of_mem (by exact ⟨rfl, c⟩)]; simp [fuse, waits, c]
      | some j => simp [fuse, waits, c]
  refine (lintegral_mono e).trans ?_
  rw [lintegral_add_left Measurable.of_discrete, lint_dark h, lintegral_indicator_const MeasurableSet.of_discrete, h.off, mul_zero, add_zero]

lemma waits_least {m : ℕ} (h : Waits m ν) {u : Rule (List Bool) (Fin 3)} (hu : u.1 (quiet m) = 0) : wait m ≤ lacks fuse ν u := by
  rw [← lint_dark h]
  refine lintegral_mono fun ⟨w, s⟩ => ?_
  by_cases c : s = quiet m
  · subst c
    cases w with
    | none => rw [dark_none]; exact zero_le
    | some j => rw [dark_at]; simp [fuse, hu]
  · rw [dark_off w c]; exact zero_le

/-- Not to take the usual way where nothing was seen loses `2` at the least. -/
lemma turns_dear {m : ℕ} (h : Waits m ν) {u : Rule (List Bool) (Fin 3)} (hu : u.1 (quiet m) ≠ 0) : 2 ≤ lacks fuse ν u := by
  have e : ∀ x : Option ℕ × List Bool, ({(none, quiet m)} : Set (Option ℕ × List Bool)).indicator (fun _ => 4) x ≤ fuse.lack (x.1, u.1 x.2) := fun x => by
    by_cases c : x = (none, quiet m)
    · subst c; simp [fuse, hu]
    · rw [Set.indicator_of_notMem (by exact c)]; exact zero_le
  refine le_trans (le_of_eq ?_) (lintegral_mono e)
  rw [lintegral_indicator_const MeasurableSet.of_discrete, h.at_, odds_none, still, ENNReal.coe_one, one_pow, one_mul]
  rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), mul_one]

lemma pow_gap {a b : ℝ} (hb : 0 ≤ b) (h : b ≤ a) (m : ℕ) : (m + 1) * (a - b) * b ^ m ≤ a ^ (m + 1) - b ^ (m + 1) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have h1 : b ^ (m + 1) ≤ a ^ (m + 1) := pow_le_pow_left₀ hb h _
    have h2 := mul_le_mul_of_nonneg_left ih hb
    have h3 := mul_le_mul_of_nonneg_left h1 (sub_nonneg.2 h)
    push_cast
    calc _ = b * ((m + 1) * (a - b) * b ^ m) + (a - b) * b ^ (m + 1) := by ring
      _ ≤ b * (a ^ (m + 1) - b ^ (m + 1)) + (a - b) * a ^ (m + 1) := add_le_add h2 h3
      _ = _ := by ring

/-- **What waiting loses in an episode falls as one over the episodes lived**, over all sizes of fault together. -/
lemma wait_up (m : ℕ) : ((m + 1 : ℕ) : ℝ≥0∞) * wait m ≤ 2⁻¹ := by
  rw [wait, ← ENNReal.tsum_mul_left]
  refine ENNReal.tsum_le_of_sum_range_le fun n => ?_
  have key : ∀ n, ∑ j ∈ range n, ((m + 1 : ℕ) : ℝ) * ((1 - (2⁻¹ : ℝ) ^ j) ^ m * (2⁻¹) ^ (j + 2)) ≤ 2⁻¹ * (1 - (2⁻¹ : ℝ) ^ n) ^ (m + 1) := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have p1 : ((2⁻¹ : ℝ)) ^ n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have p0 : (0 : ℝ) < (2⁻¹) ^ n := by positivity
      have g := pow_gap (a := 1 - (2⁻¹ : ℝ) ^ (n + 1)) (b := 1 - (2⁻¹ : ℝ) ^ n) (by linarith) (by rw [pow_succ]; linarith) m
      have e : ((m + 1 : ℕ) : ℝ) * ((1 - (2⁻¹ : ℝ) ^ n) ^ m * (2⁻¹) ^ (n + 2)) = 2⁻¹ * ((m + 1) * ((1 - (2⁻¹ : ℝ) ^ (n + 1)) - (1 - (2⁻¹ : ℝ) ^ n)) * (1 - (2⁻¹ : ℝ) ^ n) ^ m) := by push_cast; ring
      rw [e]; linarith
  have h1 : (∑ j ∈ range n, ((m + 1 : ℕ) : ℝ≥0) * ((1 - part j) ^ m * part (j + 2))) ≤ 2⁻¹ := by
    rw [← NNReal.coe_le_coe]
    push_cast
    have e : ∀ j, ((1 - part j : ℝ≥0) : ℝ) = 1 - (2⁻¹ : ℝ) ^ j := fun j => by rw [NNReal.coe_sub (part_one j)]; simp [part]
    simp only [e]
    have k2 : 2⁻¹ * (1 - (2⁻¹ : ℝ) ^ n) ^ (m + 1) ≤ 2⁻¹ := mul_le_of_le_one_right (by norm_num) (pow_le_one₀ (sub_nonneg.2 (pow_le_one₀ (by norm_num) (by norm_num))) (sub_le_self _ (by positivity)))
    exact le_trans (by simpa [part] using key n) k2
  have h2 := ENNReal.coe_le_coe.2 h1
  push_cast at h2 ⊢
  simpa using h2

/-- And no faster. -/
lemma wait_low (m : ℕ) : (32 : ℝ≥0∞)⁻¹ * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ wait m := by
  set j := Nat.log 2 (2 * (m + 1)) + 1 with hj
  have h1 : 2 * (m + 1) < 2 ^ j := Nat.lt_pow_succ_log_self (by norm_num) _
  have h2 : 2 ^ j ≤ 4 * (m + 1) := by
    have := Nat.pow_log_le_self 2 (x := 2 * (m + 1)) (by omega)
    rw [hj, pow_succ]; omega
  refine le_trans ?_ (le_tsum _ j)
  have key : ((32 : ℝ≥0)⁻¹ * ((m + 1 : ℕ) : ℝ≥0)⁻¹) ≤ (1 - part j) ^ m * part (j + 2) := by
    rw [← NNReal.coe_le_coe]
    push_cast
    rw [NNReal.coe_sub (part_one j)]
    simp only [part, NNReal.coe_pow, NNReal.coe_inv, NNReal.coe_ofNat, NNReal.coe_one]
    have m1 : (0 : ℝ) < m + 1 := by positivity
    have h1' : 2 * ((m : ℝ) + 1) ≤ 2 ^ j := by exact_mod_cast h1.le
    have h2' : (2 : ℝ) ^ j ≤ 4 * (m + 1) := by exact_mod_cast h2
    have x1 : (2⁻¹ : ℝ) ^ j ≤ (2 * ((m : ℝ) + 1))⁻¹ := by rw [inv_pow]; exact inv_anti₀ (by positivity) h1'
    have x2 : (4 * ((m : ℝ) + 1))⁻¹ ≤ (2⁻¹ : ℝ) ^ j := by rw [inv_pow]; exact inv_anti₀ (by positivity) h2'
    set x := (2⁻¹ : ℝ) ^ j with hx
    have x3 : m * x ≤ 2⁻¹ := by
      calc _ ≤ ((m : ℝ) + 1) * (2 * ((m : ℝ) + 1))⁻¹ := by gcongr; linarith
        _ = _ := by field_simp
    have x4 : x ≤ 1 := x1.trans (inv_le_one_of_one_le₀ (by linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]))
    have b := one_add_mul_le_pow (a := -x) (by linarith) m
    have b2 : (2⁻¹ : ℝ) ≤ (1 - x) ^ m := by rw [sub_eq_add_neg]; linarith
    calc (32 : ℝ)⁻¹ * ((m : ℝ) + 1)⁻¹ = 2⁻¹ * ((4 * ((m : ℝ) + 1))⁻¹ * 4⁻¹) := by rw [mul_inv]; ring
      _ ≤ (1 - x) ^ m * (x * 4⁻¹) := by gcongr
      _ = _ := by rw [pow_add, ← hx]; norm_num
  have := ENNReal.coe_le_coe.2 key
  rw [ENNReal.coe_mul, ENNReal.coe_inv (by norm_num), ENNReal.coe_inv (by positivity)] at this
  push_cast at this ⊢
  exact this

lemma says_wait {C : Says (Option ℕ) (List Bool)} (hC : Solves fuse Set.univ C) [IsProbabilityMeasure ν] {m n : ℕ} (w : Waits m ν) : C n ν ≤ (n + 1 : ℕ) * wait m := by
  have c0 : cert fuse ν ≤ wait m := (iInf_le _ (waits m)).trans (waits_lacks w)
  rw [hC n ν]
  exact (min_le_left _ _).trans (mul_le_mul_right c0 _)

lemma no_turn {m : ℕ} (w : Waits m ν) {u : Rule (List Bool) (Fin 3)} (hu : u.1 (quiet m) ≠ 0) {c c' z : ℝ≥0∞} (c1 : c ≤ (m + 1 + 1 : ℕ) * wait m) (k : lacks fuse ν u + c' ≤ lacks fuse ν (waits m) + c + z) (hz : z < 2⁻¹) : False := by
  have k2 : 2 ≤ 3 * (((m + 1 : ℕ) : ℝ≥0∞) * wait m) + z :=
    calc 2 ≤ lacks fuse ν u + c' := (turns_dear w hu).trans le_self_add
      _ ≤ lacks fuse ν (waits m) + c + z := k
      _ ≤ wait m + (m + 1 + 1 : ℕ) * wait m + z := add_le_add (add_le_add (waits_lacks w) c1) le_rfl
      _ = ((m + 3 : ℕ) : ℝ≥0∞) * wait m + z := by push_cast; ring
      _ ≤ (3 * (m + 1) : ℕ) * wait m + z := by gcongr; omega
      _ = _ := by push_cast; ring
  have k3 : (3 : ℝ≥0∞) * (((m + 1 : ℕ) : ℝ≥0∞) * wait m) + z < 2 :=
    calc _ ≤ 3 * 2⁻¹ + z := by gcongr; exact wait_up m
      _ < 3 * 2⁻¹ + 2⁻¹ := ENNReal.add_lt_add_left (by finiteness) (hz)
      _ = 2 * 2 * 2⁻¹ := by ring
      _ = 2 := by rw [mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), mul_one]
  exact absurd k2 (not_le.2 k3)

/-- **Whoever holds all it is shown and goes by ANY solution of the equation waits until it sees a fault**, however long. -/
lemma never_asks {C : Says (Option ℕ) (List Bool)} (hC : Solves fuse Set.univ C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, z m < 2⁻¹) (h : Goes fuse Set.univ C z (blank odds []) act (fun _ => push)) :
    ∀ m, Waits m (lived fuse (blank odds []) act (fun _ => push) m) ∧ (act m).1 (quiet m) = 0 := by
  have now : ∀ m, Waits m (lived fuse (blank odds []) act (fun _ => push) m) → (act m).1 (quiet m) = 0 := fun m w => by
    by_contra hu
    have k := (h m).2 (waits m) keep (Set.mem_univ _)
    simp only [kept] at k
    exact no_turn w hu (says_wait hC w) k (hz m)
  intro m
  induction m with
  | zero => exact ⟨waits_blank, now 0 waits_blank⟩
  | succ m ih => have w := waits_next ih.1 ih.2; exact ⟨w, now _ w⟩

/-- To have it looked at once, and then to go by what was shown. -/
def once (m : ℕ) : Rule (List Bool) (Fin 3) := if m = 0 then ⟨fun _ => 2, measurable_const⟩ else ⟨fun s => if s = [true] then 1 else 0, Measurable.of_discrete⟩
def hold (m : ℕ) : Rule (List Bool × Bool) (List Bool) := if m = 0 then push else keep

lemma once_loses (N : ℕ) : loses fuse (blank odds []) once hold N ≤ 4 := by
  have l1 : lacks fuse (left (told fuse (blank odds []) (once 0)) push) (once 1) = 0 := by
    rw [lacks, lint_left _ _ Measurable.of_discrete]
    refine (lint_told _ _ (F := fun x : Option ℕ × (List Bool × Bool) => fuse.lack (x.1, (once 1).1 (push.1 x.2))) Measurable.of_discrete).trans ?_
    rw [blank, lintegral_map Measurable.of_discrete (by fun_prop)]
    refine (lintegral_congr fun w => ?_).trans lintegral_zero
    change ∫⁻ o, fuse.lack (w, (once 1).1 [o]) ∂fuse.see (w, 2) = 0
    rw [fuse_see, ite_eq_right (by decide), lintegral_dirac]
    cases w <;> simp [fuse, once]
  have at_ : ∀ m, lived fuse (blank odds []) once hold (m + 1) = left (told fuse (blank odds []) (once 0)) push := fun m => by
    induction m with
    | zero => rfl
    | succ m ih => rw [lived, ih]; exact kept _ _
  rcases N with _ | N
  · simp [loses]
  rw [loses, sum_range_succ', sum_eq_zero fun m _ => by rw [at_]; exact l1, zero_add]
  change ∫⁻ x, fuse.lack (x.1, 2) ∂blank odds [] ≤ 4
  exact (lintegral_mono (g := fun _ => 4) fun x => by simp [fuse]).trans (by rw [lintegral_const, measure_univ, mul_one])

/-- To hold all keeps the critic for the whole record a solution on states. -/
lemma holds_critic : Solves fuse (Set.univ : Set (Rule (List Bool × Bool) (List Bool))) (fun m ν _ => critic fuse m ν) := fun m ν _ => by
  have back : ∀ u : Rule (List Bool) (Fin 3), critic fuse (m + 1) (left (told fuse ν u) push) = critic fuse (m + 1) (told fuse ν u) := fun u => by
    refine le_antisymm ?_ (critic_left _ _ _)
    let b : Rule (List Bool) (List Bool × Bool) := ⟨fun s => (s.tail, s.headD false), Measurable.of_discrete⟩
    have e : left (left (told fuse ν u) push) b = told fuse ν u := by
      rw [left, left, Measure.map_map (left_meas b) (left_meas push)]
      exact Measure.map_id
    exact (critic_left _ _ b).trans_eq (critic_congr e _)
  refine (critic_eq m ν).trans (congrArg _ (le_antisymm (le_iInf fun x => ?_) (le_iInf fun u => ?_)))
  · exact (iInf_le _ x.1).trans (add_le_add le_rfl (critic_left _ _ _))
  · exact (iInf_le _ (u, ⟨push, trivial⟩)).trans (add_le_add le_rfl (back u).le)

/-- **The log is lost in a body too**, its world not known, from a blank start, all writes allowed.
1. Whoever holds all it is shown and goes by ANY solution of the equation, up to a slack under `1/2`, loses `log (N + 1) / 32` or more;
2. the best on the same states loses `4` at most, for every `N`;
3. there are such agents, by the critic for the whole record, up to any slack. -/
theorem log_in_a_body :
    (∀ C, Solves fuse Set.univ C → ∀ z : ℕ → ℝ≥0∞, (∀ m, z m < 2⁻¹) → ∀ act, Goes fuse Set.univ C z (blank odds []) act (fun _ => push) →
      ∀ N : ℕ, 32⁻¹ * ENNReal.ofReal (Real.log (N + 1 : ℕ)) ≤ loses fuse (blank odds []) act (fun _ => push) N) ∧
    (∀ N, atBest (S := List Bool) fuse Set.univ N (blank odds []) ≤ 4) ∧
    Solves fuse (Set.univ : Set (Rule (List Bool × Bool) (List Bool))) (fun m ν _ => critic fuse m ν) ∧ ∀ z : ℕ → ℝ≥0∞, (∀ m, 0 < z m) → ∃ act, Goes fuse Set.univ (fun m ν _ => critic fuse m ν) z (blank odds []) act (fun _ => push) := by
  refine ⟨fun C hC z hz act h N => ?_, fun N => (best_loses (fun _ => trivial) N).trans (once_loses N), holds_critic, fun z hz => ?_⟩
  · have k := never_asks hC hz h
    calc _ ≤ 32⁻¹ * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
          refine mul_le_mul_right ((ENNReal.ofReal_le_ofReal (log_sum N)).trans (le_of_eq ?_)) _
          rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
          exact sum_congr rfl fun m _ => by rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]
      _ ≤ _ := by
          rw [mul_sum]
          exact sum_le_sum fun m _ => (wait_low m).trans (waits_least (k m).1 (k m).2)
  · have : Nonempty (Rule (List Bool) (Fin 3)) := ⟨⟨fun _ => 0, measurable_const⟩⟩
    obtain ⟨act, wr, h⟩ := agent_exists fuse {push} (fun m ν _ => critic fuse m ν) ⟨push, rfl⟩ hz (blank odds [])
    obtain rfl : wr = fun _ => push := funext fun m => (h m).1
    refine ⟨act, fun m => ⟨trivial, fun u g _ => ((h m).2 u push rfl).trans ?_⟩⟩
    refine add_le_add (add_le_add le_rfl ?_) le_rfl
    refine le_trans ?_ (critic_left (m + 1) _ g)
    let b : Rule (List Bool) (List Bool × Bool) := ⟨fun s => (s.tail, s.headD false), Measurable.of_discrete⟩
    have e : left (left (told fuse (lived fuse (blank odds []) act (fun _ => push) m) u) push) b = told fuse (lived fuse (blank odds []) act (fun _ => push) m) u := by
      rw [left, left, Measure.map_map (left_meas b) (left_meas push)]
      exact Measure.map_id
    exact (critic_left _ _ b).trans_eq (critic_congr e _)
end Fuse

/-! ## A memory that can't be written over -/

section Full
open OneEquation.Checks
local instance : MeasurableSpace (Option Bool) := ⊤
local instance : DiscreteMeasurableSpace (Option Bool) := ⟨fun _ => trivial⟩

/-- The world is two bits. Two ways guess the first (`0`, `1`): right loses `2`, wrong `8`. Two guess the second (`2`, `3`): right loses nothing, wrong `40`. These four show the first bit. The last asks for the second and loses `200`. -/
def pairLoss (x : (Bool × Bool) × Fin 5) : ℕ :=
  if x.2 = 0 then (if x.1.1 then 8 else 2) else if x.2 = 1 then (if x.1.1 then 2 else 8) else if x.2 = 2 then (if x.1.2 then 40 else 0) else if x.2 = 3 then (if x.1.2 then 0 else 40) else 200
def pairSee (x : (Bool × Bool) × Fin 5) : Bool := if x.2 = 4 then x.1.2 else x.1.1
noncomputable def pair : Body (Bool × Bool) (Fin 5) Bool := counted pairLoss pairSee

/-- The writes of a memory that takes one bit and then is full. It may always be left as it is. -/
def fills : Set (Rule (Option Bool × Bool) (Option Bool)) := {g | ∀ b o, g.1 (some b, o) = some b}
lemma keep_fills : keep ∈ fills := fun _ _ => rfl

lemma pair_lacks (f : Bool × Bool → Option Bool) (u : Rule (Option Bool) (Fin 5)) : lacks pair (OneEquation.Checks.held f) u = 4⁻¹ * ((∑ w, pairLoss (w, u.1 (f w)) : ℕ) : ℝ≥0∞) := by
  have := held_lacks (loss := pairLoss) (see := pairSee) f u
  rw [show ((Fintype.card (Bool × Bool) : ℕ) : ℝ≥0∞) = 4 by simp] at this
  exact this
lemma of_four (n : ℕ) : (4 : ℝ≥0∞)⁻¹ * ((4 * n : ℕ) : ℝ≥0∞) = n := by push_cast; rw [← mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul]
lemma pair_ge {f : Bool × Bool → Option Bool} {u : Rule (Option Bool) (Fin 5)} {n : ℕ} (h : 4 * n ≤ ∑ w, pairLoss (w, u.1 (f w))) : (n : ℝ≥0∞) ≤ lacks pair (OneEquation.Checks.held f) u := by
  rw [pair_lacks, ← of_four n]; gcongr
lemma pair_le {f : Bool × Bool → Option Bool} {u : Rule (Option Bool) (Fin 5)} {n : ℕ} (h : ∑ w, pairLoss (w, u.1 (f w)) ≤ 4 * n) : lacks pair (OneEquation.Checks.held f) u ≤ n := by
  rw [pair_lacks, ← of_four n]; gcongr

local instance : IsProbabilityMeasure (blank (OneEquation.Checks.even (Bool × Bool)) (none : Option Bool)) := inferInstanceAs (IsProbabilityMeasure (OneEquation.Checks.held fun _ => none))

/-- **That a write may do as from the blank state is needed** (`asIf s₀ g ∈ G`), though the start is blank. Where a memory of one bit can be written once only, EVERY agent that goes by ANY solution of the equation fills it in its first episode with what helps soon, and loses `1` in each episode for ever; another on the same memory loses `200` in all. -/
theorem filled {C : Says (Bool × Bool) (Option Bool)} (hC : Solves pair fills C) {z : ℕ → ℝ≥0∞} (hz : z 0 < 1) {act : ℕ → Rule (Option Bool) (Fin 5)} {wr : ℕ → Rule (Option Bool × Bool) (Option Bool)}
    (h : Goes pair fills C z (blank (OneEquation.Checks.even (Bool × Bool)) none) act wr) (N : ℕ) :
    N ≤ loses pair (blank (OneEquation.Checks.even (Bool × Bool)) none) act wr N ∧
    ∃ act' wr', (∀ m, wr' m ∈ fills) ∧ loses pair (blank (OneEquation.Checks.even (Bool × Bool)) none) act' wr' N ≤ 200 := by
  have b0 : blank (OneEquation.Checks.even (Bool × Bool)) (none : Option Bool) = OneEquation.Checks.held fun _ => none := rfl
  simp only [b0] at h ⊢
  constructor
  · let u : Rule (Option Bool) (Fin 5) := ⟨fun _ => 0, measurable_const⟩
    let g : Rule (Option Bool × Bool) (Option Bool) := ⟨fun x => if x.1 = none then some x.2 else x.1, Measurable.of_discrete⟩
    have hg : g ∈ fills := fun b o => by simp [g]
    have nx : ∀ (f : Bool × Bool → Option Bool) (u : Rule (Option Bool) (Fin 5)) (g : Rule (Option Bool × Bool) (Option Bool)), left (told pair (OneEquation.Checks.held f) u) g = OneEquation.Checks.held fun w => g.1 (f w, pairSee (w, u.1 (f w))) := fun f u g => by
      rw [pair, held_told, held_left]
    have k := (h 0).2 u g hg
    change lacks pair (OneEquation.Checks.held fun _ => none) (act 0) + C 1 (left (told pair (OneEquation.Checks.held fun _ => none) (act 0)) (wr 0)) ≤ lacks pair (OneEquation.Checks.held fun _ => none) u + C 1 (left (told pair (OneEquation.Checks.held fun _ => none) u) g) + z 0 at k
    simp only [nx] at k
    have c1 : C 1 (OneEquation.Checks.held fun w : Bool × Bool => g.1 (none, pairSee (w, u.1 none))) ≤ 4 := by
      refine (hC 1 _).trans_le ((min_le_left _ _).trans ?_)
      have : cert pair (OneEquation.Checks.held fun w : Bool × Bool => g.1 (none, pairSee (w, u.1 none))) ≤ (2 : ℕ) := (iInf_le _ ⟨fun s => if s = some true then 1 else 0, Measurable.of_discrete⟩).trans (pair_le (by simp only [g, u, ite_true]; decide +kernel))
      refine (mul_le_mul_right this _).trans ?_
      norm_num
    have l0 : lacks pair (OneEquation.Checks.held fun _ => none) u ≤ (5 : ℕ) := pair_le (by simp only [u]; decide +kernel)
    have k1 : lacks pair (OneEquation.Checks.held fun _ => none) (act 0) + C 1 (OneEquation.Checks.held fun w : Bool × Bool => (wr 0).1 (none, pairSee (w, (act 0).1 none))) < 10 := calc
      _ ≤ ((5 : ℕ) : ℝ≥0∞) + 4 + z 0 := k.trans (add_le_add (add_le_add l0 c1) le_rfl)
      _ < ((5 : ℕ) : ℝ≥0∞) + 4 + 1 := ENNReal.add_lt_add_left (by norm_num) hz
      _ = 10 := by norm_num
    have five : ∀ u : Rule (Option Bool) (Fin 5), ((5 : ℕ) : ℝ≥0∞) ≤ lacks pair (OneEquation.Checks.held fun _ => none) u := fun u => pair_ge (by
      generalize u.1 none = x; revert x; decide +kernel)
    have u0 : (act 0).1 none = 0 ∨ (act 0).1 none = 1 := by
      by_contra c
      have : ((10 : ℕ) : ℝ≥0∞) ≤ lacks pair (OneEquation.Checks.held fun _ => none) (act 0) := pair_ge (by
        revert c; generalize (act 0).1 none = x; revert x; decide +kernel)
      exact absurd ((this.trans le_self_add).trans_lt k1) (by norm_num)
    have sees : ∀ w : Bool × Bool, pairSee (w, (act 0).1 none) = w.1 := fun w => by rcases u0 with e | e <;> rw [e] <;> rfl
    simp only [sees] at k1
    obtain ⟨a, x, hx⟩ : ∃ a x, (wr 0).1 (none, a) = some x := by
      by_contra c
      push Not at c
      have e : (fun w : Bool × Bool => (wr 0).1 (none, w.1)) = fun _ => none := funext fun w => Option.eq_none_iff_forall_ne_some.2 (c w.1)
      simp only [e] at k1
      have : (5 : ℝ≥0∞) ≤ C 1 (OneEquation.Checks.held fun _ : Bool × Bool => none) := by
        refine (le_min ?_ (le_iInf fun x => ?_)).trans_eq (hC 1 _).symm
        · have h5 : (5 : ℝ≥0∞) ≤ cert pair (OneEquation.Checks.held fun _ : Bool × Bool => none) := le_iInf fun u => by exact_mod_cast five u
          exact h5.trans (le_mul_of_one_le_left' (by norm_num))
        · refine le_trans ?_ le_self_add
          exact_mod_cast five x.1
      have k2 := (add_le_add (five (act 0)) this).trans_lt k1
      norm_num at k2
    have stuck : ∀ m, ∀ b, nowIs pairSee (fun _ => none) act wr (m + 1) (a, b) = some x := fun m b => by
      induction m with
      | zero => change (wr 0).1 (none, pairSee ((a, b), (act 0).1 none)) = _; rw [sees, hx]
      | succ m ih =>
        change (wr (m + 1)).1 (nowIs pairSee (fun _ => none) act wr (m + 1) (a, b), _) = _
        rw [ih]; exact (h (m + 1)).1 x _
    rw [loses, ← mul_one (N : ℝ≥0∞), ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
    refine sum_le_sum fun m _ => ?_
    have e1 : lived pair (OneEquation.Checks.held fun _ => none) act wr m = OneEquation.Checks.held (nowIs pairSee (fun _ => none) act wr m) := held_lived _ _ _ _
    rw [e1]
    have g1 : 4 * 1 ≤ ∑ w, pairLoss (w, (act m).1 (nowIs pairSee (fun _ => none) act wr m w)) := by
      cases m with
      | zero =>
        change 4 * 1 ≤ ∑ w, pairLoss (w, (act 0).1 none)
        generalize (act 0).1 none = x; revert x; decide +kernel
      | succ m =>
        have two : ∀ a v, 4 * 1 ≤ pairLoss ((a, true), v) + pairLoss ((a, false), v) := by decide +kernel
        refine (two a ((act (m + 1)).1 (some x))).trans ?_
        have e : ∀ b, (act (m + 1)).1 (some x) = (act (m + 1)).1 (nowIs pairSee (fun _ => none) act wr (m + 1) (a, b)) := fun b => by rw [stuck]
        have := sum_le_univ_sum_of_nonneg (s := {(a, true), (a, false)}) (f := fun w => pairLoss (w, (act (m + 1)).1 (nowIs pairSee (fun _ => none) act wr (m + 1) w))) fun _ => Nat.zero_le _
        rw [sum_pair (by simp)] at this
        simpa only [stuck] using this
    have := pair_ge g1
    simpa using this
  · let act' : ℕ → Rule (Option Bool) (Fin 5) := fun m => ⟨fun s => if m = 0 then 4 else if s = some true then 3 else 2, Measurable.of_discrete⟩
    let wr' : ℕ → Rule (Option Bool × Bool) (Option Bool) := fun m => ⟨fun x => if x.1 = none then some x.2 else x.1, Measurable.of_discrete⟩
    have now : ∀ m, nowIs pairSee (fun _ => none) act' wr' (m + 1) = fun w => some w.2 := fun m => by
      induction m with
      | zero => funext w; simp [nowIs, act', wr', pairSee]
      | succ m ih => funext w; rw [nowIs, ih]; simp [wr']
    refine ⟨act', wr', fun m b o => by simp [wr'], ?_⟩
    have no : ∀ w : Bool × Bool, pairLoss (w, if some w.2 = some true then 3 else 2) = 0 := by decide +kernel
    have free : ∀ m w, pairLoss (w, (act' (m + 1)).1 (nowIs pairSee (fun _ => none) act' wr' (m + 1) w)) = 0 := fun m w => by
      rw [now]; exact no w
    have := one_dear (f₀ := fun _ : Bool × Bool => (none : Option Bool)) (see := pairSee) (loss := pairLoss) free (K := 200) (fun _ => rfl) N
    exact_mod_cast this
end Full

end Checks
end OneTheorem
end Bamdp

#print axioms Bamdp.OneTheorem.Checks.tells_iff
#print axioms Bamdp.OneTheorem.Checks.price
#print axioms Bamdp.OneTheorem.Checks.log_in_a_body
#print axioms Bamdp.OneTheorem.Checks.filled
