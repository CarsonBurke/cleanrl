import BamdpPractice

/-!
# Build, test and live by one formula

`BamdpFinds` follows the largest claim. It does not count what an episode teaches: with ten skills of which one pays, and probes that show a tenth of a skill's pay
at once, it builds skill after skill. Here an act is charged what it is expected to lose, and learning needs no term of its own.

A life of `N` episodes. There are finitely many lines of practice. Practice `k` of line `i` shows `y i k ω` and pays `q i k ω`; every state on the way is saved. World and
lines may be tied together in any way, and a practice may pay, show progress, show nothing, or tell about other lines only.

**The rule** (`Fair`). Two prices, both expected on what is believed now:
* the next practice of a line: the best pay of the world less what the practice pays;
* stopping: the least, over the states, of what is lost by building that state and living by it, against an agent that is told the world and has to build as well (`told`).
The next act is drawn with chance as one over its price. Nothing else is set: no width, bonus, budget, phase, or longest building time.

* `practise_or_stop`: whatever the prior, the rule loses at most (lines + 1) times what any plan loses that practises as it likes and stops. The proof is one induction. Follow
  the other plan to its first act that the history does not already know. The rule draws that act with the same expected spending as every other act, and if it does, that act
  is gone from what the plan has left. Practice of other lines never adds to what is left.
* `build_test_live`: the same for the pay of a whole life, last episode included.
* `any_agent`: against any agent that mixes practice and living for `N` episodes, sees pay without noise and does not go back to a saved state to practise from it again; the Bayes
  optimum among these is included, one that does go back is not. At most (lines + 1) times its loss plus the best pay of the world for each episode it practised. This says nothing if
  that agent practises more than 1/(lines + 1) of its life.
* `probes_found`: `K` skills, one good, `M` practices to build it, one probe each. The rule loses at most `(2 K + 1) K`, whatever `M` and `N` are.
* `rule_exists`, `told_mark`: the rule exists for bounded pay, and what an agent told the world makes is an admissible benchmark.

Practice goes episode by episode, so the building time and what comes of building may be unknown, a line may be dropped at any time and taken up again, and no term for a longest
plan at the end of life is needed.

**The factor.** `forecast_needed` in `BamdpPractice` shows that a rule which sees the losses of a bounded number of next practices has no factor below the number of lines, for
another charge (no stopping). So for a price of this kind the number of lines is not an artefact of the proof there. For independent lines the index rule of
`BamdpPractice` has `1 + e`, but its loss counts all building as lost, and it has no act of stopping.

**The charge.** Practice is charged in full even if the state it reaches is the one to live by. This cannot be replaced by the loss against the agent told the world from the present
state on, with that loss per bit of what is learned as the price (computed, job 47220): two skills take 100 episodes each, `N` is a million; one is known to pay 1 or a hair more, the other 1
or, with chance .001, 2. That rule loses 100; building the second first loses .01.

**What was computed** (job 47225, seed 1, 200 lives each; loss against an agent told the world that has to build as well).
* One good skill of 10, `M` = 100, `N` = 1000, told 900: the rule loses 18 (error 1), its bound is 112, one probe after the other loses 5.3. The rule of `BamdpFinds` makes 447.
  The same if a probe tells about another skill, and for `N` = 5000.
* 8 independent skills, good with chance .1 or .5: 4 to 7, bound 32 to 37.
* The two worlds of `tests_skipped`, `N` = 100 or 1000: .3 to 4.3 of 9 to 857, bounds .8 to 5.4.
* Three lines that are dead or done after 10, 20 or 40 practices, worth 1 or .6: `N` = 100, 1000, 10000: 13 of 67, 37 of 809, 21 of 8229; bound 100, 116, 116.

**A plainer rule** (found by the reviewer, scripts in `review/build/`, not in Lean here): spend evenly on all lines and draw only the stop, with chance (spent per line) / (what stopping loses
now). By that review it loses at most (lines + 1) times (the plan's dearest single line plus its stopping loss), and an episode's pay per line; this is sharper where a plan uses several lines.
There, too, a belief in too high a best pay makes the rule never stop.

What it does not say.
* The rule is given exact expectations under its belief. How to have them is not dealt with.
* A practice moves its own line only. Skills that feed each other are one line for each order of practice, and then the factor is large. `BamdpFinds` covers them.
* The pay of a saved state is what it was when it was reached. Pay noise that has to be averaged away is not in `any_agent`; `practise_or_stop` allows it, with a line for each state that is tried again.
* The factor is empty until the life is longer than (lines + 1) times what testing costs: about 112 episodes in the first world, far more with many lines.
* Lines whose next practice shows nothing new are still drawn. Leaving them out would help and is not proved.
* Agents compared with take no lots; an agent with lots is an average of such agents.
No claim that anything here is new. The balancing of spending over targets is that of `BamdpTarget` and `BamdpPractice`.
-/

open MeasureTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Build
open Practice

/-! ### Practise or stop -/

/-- A plan: practise a line and go on by what it shows, or stop with `x`. -/
inductive Plan (I O X : Type*)
  | stop (x : X) : Plan I O X
  | go (i : I) (next : O → Plan I O X) : Plan I O X

section Core
variable {Ω I O X : Type*} {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞} {ρ : X → Ω → ℝ≥0∞}

/-- What a plan loses in world `ω` when line `i` was practised `c i` times before: `f i k ω` for practice `k` of line `i`, `ρ x ω` for stopping with `x`. -/
noncomputable def cost (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (ρ : X → Ω → ℝ≥0∞) (ω : Ω) : Plan I O X → (I → ℕ) → ℝ≥0∞
  | .stop x, _ => ρ x ω
  | .go i k, c => f i (c i) ω + cost y f ρ ω (k (y i (c i) ω)) fun j => c j + if i = j then 1 else 0

variable [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {μ : Measure Ω}

/-- Expected loss, on the worlds that fit `H`, of the next practice of a line, or of stopping now with `x`. -/
noncomputable def price (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (ρ : X → Ω → ℝ≥0∞) (H : List (I × O)) (x : X) : Option I → ℝ≥0∞
  | none => ∫⁻ ω in {ω | fits y ω H}, ρ x ω ∂μ
  | some i => ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ

/-- **The rule.** `g H` is the stop with least expected loss. The next act, a practice of some line or stopping, is drawn with chance as one over
its expected loss: the same expected loss is spent on each. -/
structure Fair (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (ρ : X → Ω → ℝ≥0∞) (p : List (I × O) → Option I → ℝ≥0∞)
    (g : List (I × O) → X) : Prop where
  one : ∀ H, ∑ a, p H a = 1
  best : ∀ H x, price μ y f ρ H (g H) none ≤ price μ y f ρ H x none
  same : ∀ H a b, p H a * price μ y f ρ H (g H) a ≤ p H b * price μ y f ρ H (g H) b

/-- Expected loss of the rule over at most `n` more acts. -/
noncomputable def spend (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (ρ : X → Ω → ℝ≥0∞) (p : List (I × O) → Option I → ℝ≥0∞)
    (g : List (I × O) → X) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => p H none * price μ y f ρ H (g H) none +
      ∑ i, p H (some i) * (price μ y f ρ H (g H) (some i) + ∑' o, spend μ y f ρ p g n ((i, o) :: H))

variable {p : List (I × O) → Option I → ℝ≥0∞} {g : List (I × O) → X}

/-- From any history the rule loses at most (lines + 1) times what is left of any plan. The plan may be behind the history, not ahead of it. -/
lemma spend_le (hy : ∀ i k, Measurable (y i k)) (hf : ∀ i k, Measurable (f i k)) (hp : Fair μ y f ρ p g) :
    ∀ n (T : Plan I O X) H c, (∀ i, c i ≤ tries i H) →
      spend μ y f ρ p g n H ≤ (Fintype.card I + 1) * ∫⁻ ω in {ω | fits y ω H}, cost y f ρ ω T c ∂μ := by
  intro n
  induction n with
  | zero => intro T H c _; simp [spend]
  | succ n ih =>
    intro T
    set K : ℝ≥0∞ := (Fintype.card I : ℝ≥0∞) + 1 with hK
    -- one act: if some act `b` lowers what is left by its own price, the claim holds
    have step : ∀ (R : ℝ≥0∞) H (b : Option I) (W : I → ℝ≥0∞), (∀ i, ∑' o, spend μ y f ρ p g n ((i, o) :: H) ≤ K * W i) → (∀ i, W i ≤ R) →
        (b.elim (price μ y f ρ H (g H) none ≤ R) fun i => price μ y f ρ H (g H) (some i) + W i ≤ R) → spend μ y f ρ p g (n + 1) H ≤ K * R := by
      intro R H b W h1 h2 h3
      have h4 : ∑ a, p H a * price μ y f ρ H (g H) a ≤ K * (p H b * price μ y f ρ H (g H) b) := by
        refine (Finset.sum_le_card_nsmul _ _ _ fun a _ => hp.same H a b).trans ?_
        rw [nsmul_eq_mul, Finset.card_univ, Fintype.card_option, Nat.cast_add, Nat.cast_one]
      have h5 : p H b * price μ y f ρ H (g H) b + ∑ i, p H (some i) * W i ≤ R := by
        have h6 : p H b * price μ y f ρ H (g H) b + ∑ i, p H (some i) * W i ≤ p H none * R + ∑ i, p H (some i) * R := by
          cases b with
          | none => exact add_le_add (mul_le_mul_right h3 _) (Finset.sum_le_sum fun i _ => mul_le_mul_right (h2 i) _)
          | some b =>
            rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b), ← add_assoc, ← mul_add]
            refine (add_le_add (mul_le_mul_right h3 _) (Finset.sum_le_sum fun i _ => mul_le_mul_right (h2 i) _)).trans ?_
            rw [Finset.add_sum_erase _ (fun i => p H (some i) * R) (Finset.mem_univ b)]; exact le_add_self
        refine h6.trans (le_of_eq ?_)
        rw [← Fintype.sum_option (fun a => p H a * R), ← Finset.sum_mul, hp.one, one_mul]
      calc spend μ y f ρ p g (n + 1) H = ∑ a, p H a * price μ y f ρ H (g H) a + ∑ i, p H (some i) * ∑' o, spend μ y f ρ p g n ((i, o) :: H) := by
            rw [spend, Fintype.sum_option, add_assoc, ← Finset.sum_add_distrib]; simp only [mul_add]
        _ ≤ K * (p H b * price μ y f ρ H (g H) b) + ∑ i, p H (some i) * (K * W i) :=
            add_le_add h4 (Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _)
        _ = K * (p H b * price μ y f ρ H (g H) b + ∑ i, p H (some i) * W i) := by
            rw [mul_add, Finset.mul_sum]; congr 1; exact Finset.sum_congr rfl fun i _ => by ring
        _ ≤ K * R := mul_le_mul_right h5 _
    -- an act that the plan does not take next leaves the plan as it is
    have keep : ∀ (T : Plan I O X) H c, (∀ i, c i ≤ tries i H) → ∀ i,
        ∑' o, spend μ y f ρ p g n ((i, o) :: H) ≤ K * ∫⁻ ω in {ω | fits y ω H}, cost y f ρ ω T c ∂μ := by
      intro T H c hc i
      rw [← split_outcome hy H i, ← ENNReal.tsum_mul_left]
      exact tsum_le_tsum fun o => ih T _ c fun j => (hc j).trans (Nat.le_add_right _ _)
    induction T with
    | stop x => intro H c hc; exact step _ H none (fun _ => _) (keep _ H c hc) (fun _ => le_rfl) (hp.best H x)
    | go b k ihT =>
      intro H c hc
      by_cases hb : c b < tries b H
      · -- the history knows what this practice shows
        by_cases hne : ∃ ω₀, fits y ω₀ H
        · obtain ⟨ω₀, h0⟩ := hne
          refine (ihT (y b (c b) ω₀) H (fun j => c j + if b = j then 1 else 0) fun j => ?_).trans (mul_le_mul_right ?_ _)
          · by_cases h : b = j
            · subst h; simpa using hb
            · simpa [h] using hc j
          · refine setLIntegral_mono' (fits_meas hy H) fun ω hω => ?_
            rw [cost, fits_agree h0 hω hb]; exact le_add_self
        · have he : {ω | fits y ω H} = ∅ := Set.eq_empty_of_forall_notMem fun ω h => hne ⟨ω, h⟩
          have h7 := keep (.go b k) H c hc
          refine step _ H none (fun _ => _) h7 (fun _ => le_rfl) ?_
          simp [price, he]
      · have hb' : c b = tries b H := le_antisymm (hc b) (not_lt.1 hb)
        set R := ∫⁻ ω in {ω | fits y ω H}, cost y f ρ ω (.go b k) c ∂μ with hR
        set R' := ∫⁻ ω in {ω | fits y ω H}, cost y f ρ ω (k (y b (c b) ω)) (fun j => c j + if b = j then 1 else 0) ∂μ with hR'
        have h8 : price μ y f ρ H (g H) (some b) + R' = R := by
          rw [price, hR', hR, ← lintegral_add_left (hf _ _), ← hb']; rfl
        refine step R H (some b) (fun i => if i = b then R' else R) (fun i => ?_) (fun i => ?_) ?_
        · by_cases hi : i = b
          · subst hi
            rw [ite_eq_left rfl, hR', ← split_outcome hy H i, ← ENNReal.tsum_mul_left]
            refine tsum_le_tsum fun o => (ih (k o) ((i, o) :: H) (fun j => c j + if i = j then 1 else 0) fun j => Nat.add_le_add_right (hc j) _).trans
              (mul_le_mul_right (le_of_eq (setLIntegral_congr_fun (fits_meas hy _) fun ω hω => ?_)) _)
            have : y i (c i) ω = o := by rw [hb']; exact hω.2
            simp only [this]
          · rw [ite_eq_right hi]; exact keep _ H c hc i
        · split_ifs
          · rw [← h8]; exact le_add_self
          · exact le_rfl
        · simp only [Option.elim, ite_true]; exact h8.le

/-- **One rule, any prior.** Lines tied together in any way, any losses, any plan that practises as it likes and stops: the rule loses at most
(number of lines + 1) times as much. -/
theorem practise_or_stop (hy : ∀ i k, Measurable (y i k)) (hf : ∀ i k, Measurable (f i k)) (hp : Fair μ y f ρ p g) (n : ℕ) (T : Plan I O X) :
    spend μ y f ρ p g n [] ≤ (Fintype.card I + 1) * ∫⁻ ω, cost y f ρ ω T (fun _ => 0) ∂μ := by
  simpa [fits] using spend_le hy hf hp n T [] (fun _ => 0) fun _ => Nat.zero_le _

/-- The rule exists for bounded losses and finitely many ways to stop. -/
theorem fair_exists [Finite X] [Nonempty X] [IsFiniteMeasure μ] {B : ℝ≥0∞} (hB : B ≠ ⊤) (hf : ∀ i k ω, f i k ω ≤ B) (hρ : ∀ x ω, ρ x ω ≤ B) :
    ∃ p g, Fair μ y f ρ p g := by
  have hint : ∀ (h : Ω → ℝ≥0∞) (S : Set Ω), (∀ ω, h ω ≤ B) → ∫⁻ ω in S, h ω ∂μ ≠ ⊤ := fun h S hh =>
    ((lintegral_mono hh).trans_lt (by rw [lintegral_const]; exact ENNReal.mul_lt_top hB.lt_top (measure_lt_top _ _))).ne
  choose g hg using fun H => Finite.exists_min fun x => price μ y f ρ H x none
  have key : ∀ L : Option I → ℝ≥0∞, (∀ a, L a ≠ ⊤) → ∃ q : Option I → ℝ≥0∞, ∑ a, q a = 1 ∧ ∀ a b, q a * L a ≤ q b * L b := by
    intro L hL
    by_cases h0 : ∃ a, L a = 0
    · obtain ⟨a, ha⟩ := h0
      refine ⟨fun b => if b = a then 1 else 0, by simp, fun b c => ?_⟩
      by_cases hb : b = a
      · subst hb; simp [ha]
      · simp [hb]
    · push Not at h0
      have h1 : ∑ a, (L a)⁻¹ ≠ 0 := fun h => ENNReal.inv_ne_zero.2 (hL none) (Finset.sum_eq_zero_iff.1 h none (Finset.mem_univ _))
      have h2 : ∑ a, (L a)⁻¹ ≠ ⊤ := ENNReal.sum_ne_top.2 fun a _ => ENNReal.inv_ne_top.2 (h0 a)
      refine ⟨fun a => (L a)⁻¹ * (∑ b, (L b)⁻¹)⁻¹, by rw [← Finset.sum_mul, ENNReal.mul_inv_cancel h1 h2], fun a b => le_of_eq ?_⟩
      rw [mul_right_comm, mul_right_comm (L b)⁻¹, ENNReal.inv_mul_cancel (h0 a) (hL a), ENNReal.inv_mul_cancel (h0 b) (hL b)]
  choose p h1 h2 using fun H => key (price μ y f ρ H (g H)) fun a => by
    cases a with
    | none => exact hint _ _ (hρ _)
    | some i => exact hint _ _ (hf i _)
  exact ⟨p, g, h1, hg, h2⟩

end Core

/-! ### A life of `N` episodes -/

section Life
variable {Ω I O : Type*} {N : ℕ} {q : I → ℕ → Ω → ℝ} {top V : Ω → ℝ} {ω : Ω}

/-- Loss of practice `k` of line `i`: the best pay of the world less what the practice pays. -/
noncomputable def drill (q : I → ℕ → Ω → ℝ) (top : Ω → ℝ) (i : I) (k : ℕ) (ω : Ω) : ℝ≥0∞ := ENNReal.ofReal (top ω - q i k ω)

/-- Pay of a whole life that builds the state after practice `k` of line `i` at once and lives by it: what the practices before it pay, then its pay in the
`N - k` episodes left. -/
noncomputable def course (N : ℕ) (q : I → ℕ → Ω → ℝ) (i : I) (k : ℕ) (ω : Ω) : ℝ := ∑ j ∈ Finset.range k, q i j ω + q i k ω * (N - k : ℕ)

/-- Loss of building state `x` from nothing and living by it. -/
noncomputable def settle (N : ℕ) (q : I → ℕ → Ω → ℝ) (V : Ω → ℝ) (x : I × Fin N) (ω : Ω) : ℝ≥0∞ := ENNReal.ofReal (V ω - course N q x.1 x.2 ω)

/-- Pay of the practices in a history. -/
noncomputable def made (q : I → ℕ → Ω → ℝ) (ω : Ω) : List (I × O) → ℝ
  | [] => 0
  | e :: H => made q ω H + q e.1 (tries e.1 H) ω

/-- What a pay benchmark `V` has to satisfy: it is at least what building one state at once and living by it pays, and at most the best pay in every episode. The most
that an agent told the world can make satisfies both. Pay of an episode is never negative. -/
structure Mark (N : ℕ) (q : I → ℕ → Ω → ℝ) (top V : Ω → ℝ) : Prop where
  pos : ∀ i k ω, 0 ≤ q i k ω
  le : ∀ i k ω, q i k ω ≤ top ω
  low : ∀ i k ω, k < N → course N q i k ω ≤ V ω
  high : ∀ ω, V ω ≤ N * top ω

variable [MeasurableSpace Ω] [Fintype I] {μ : Measure Ω} {y : I → ℕ → Ω → O} {p : List (I × O) → Option I → ℝ≥0∞} {g : List (I × O) → I × Fin N}

/-- Pay of `n` more episodes that build what is missing of state `k` of line `i`, practised `r` times before, and live by it. -/
noncomputable def finish (q : I → ℕ → Ω → ℝ) (i : I) (k r n : ℕ) (ω : Ω) : ℝ :=
  ∑ j ∈ Finset.Ico r (min k (r + n)), q i j ω + q i k ω * (n - (k - r) : ℕ)

/-- Expected `V` less the pay of the rule's whole life, with `n` episodes left. An act is one practice. After stopping with `x` the life is spent on what is missing
of `x` and then on living by it. -/
noncomputable def lost (μ : Measure Ω) (y : I → ℕ → Ω → O) (q : I → ℕ → Ω → ℝ) (V : Ω → ℝ) (p : List (I × O) → Option I → ℝ≥0∞) (g : List (I × O) → I × Fin N) :
    ℕ → List (I × O) → ℝ≥0∞
  | 0, H => ∫⁻ ω in {ω | fits y ω H}, ENNReal.ofReal (V ω - made q ω H) ∂μ
  | n + 1, H => p H none * ∫⁻ ω in {ω | fits y ω H},
        ENNReal.ofReal (V ω - made q ω H - finish q (g H).1 (g H).2 (tries (g H).1 H) (n + 1) ω) ∂μ +
      ∑ i, p H (some i) * ∑' o, lost μ y q V p g n ((i, o) :: H)

variable [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

lemma finish_ge (h : Mark N q top V) (i : I) {k r n m : ℕ} (hk : k < N) (hr : r ≤ m) (hn : n + m = N) (ω : Ω) :
    course N q i k ω ≤ m * top ω + finish q i k r n ω := by
  have hs : ∀ a b, a ≤ b → ∑ j ∈ Finset.Ico a b, q i j ω ≤ ((b : ℝ) - a) * top ω := fun a b hab => by
    refine (Finset.sum_le_card_nsmul _ _ _ fun j _ => h.le i j ω).trans (le_of_eq ?_)
    rw [nsmul_eq_mul, Nat.card_Ico, Nat.cast_sub hab]
  have a1 := h.pos i k ω
  have a2 := h.le i k ω
  have hN : (n : ℝ) + m = N := by exact_mod_cast hn
  have hkN : (k : ℝ) ≤ N := by exact_mod_cast hk.le
  rw [course, finish, Finset.range_eq_Ico, Nat.cast_sub hk.le]
  rcases le_total k r with h1 | h1
  · rw [Finset.Ico_eq_empty_of_le (by omega : min k (r + n) ≤ r), Finset.sum_empty, zero_add, Nat.sub_eq_zero_of_le h1, Nat.sub_zero]
    have h2 : (k : ℝ) ≤ m := by exact_mod_cast h1.trans hr
    have := hs 0 k (Nat.zero_le _)
    simp only [Nat.cast_zero, sub_zero] at this
    nlinarith [mul_le_mul_of_nonneg_left a2 (sub_nonneg.2 h2)]
  · have h2 : (r : ℝ) ≤ m := by exact_mod_cast hr
    have b0 := hs 0 r (Nat.zero_le _)
    simp only [Nat.cast_zero, sub_zero] at b0
    rcases le_total k (r + n) with h3 | h3
    · rw [min_eq_left h3, ← Finset.sum_Ico_consecutive _ (Nat.zero_le r) h1, Nat.cast_sub (by omega), Nat.cast_sub h1]
      nlinarith [mul_le_mul_of_nonneg_left a2 (sub_nonneg.2 h2)]
    · rw [min_eq_right h3, ← Finset.sum_Ico_consecutive _ (Nat.zero_le r) h1, ← Finset.sum_Ico_consecutive _ (Nat.le_add_right r n) h3, Nat.sub_eq_zero_of_le (by omega : n ≤ k - r)]
      have b1 := hs _ _ h3
      push_cast at b1 ⊢
      nlinarith [mul_le_mul_of_nonneg_left a2 (sub_nonneg.2 hkN)]

/-- The life loses no more than its acts are charged. -/
lemma lost_le (hy : ∀ i k, Measurable (y i k)) (hq : ∀ i k, Measurable (q i k)) (ht : Measurable top) (h : Mark N q top V)
    (hp : Fair μ y (drill q top) (settle N q V) p g) : ∀ n H, n + H.length = N →
      lost μ y q V p g n H ≤ ∫⁻ ω in {ω | fits y ω H}, ENNReal.ofReal (H.length * top ω - made q ω H) ∂μ + spend μ y (drill q top) (settle N q V) p g n H := by
  have mm : ∀ H : List (I × O), Measurable fun ω => made q ω H := fun H => by
    induction H with
    | nil => exact measurable_const
    | cons e H ih => exact ih.add (hq _ _)
  intro n
  induction n with
  | zero =>
    intro H hn
    rw [lost, spend, add_zero]
    refine lintegral_mono fun ω => ENNReal.ofReal_le_ofReal ?_
    have := h.high ω; rw [← hn, zero_add] at this; linarith
  | succ n ih =>
    intro H hn
    set U := ∫⁻ ω in {ω | fits y ω H}, ENNReal.ofReal (H.length * top ω - made q ω H) ∂μ
    have mU : Measurable fun ω => ENNReal.ofReal (H.length * top ω - made q ω H) := ((ht.const_mul _).sub (mm H)).ennreal_ofReal
    have h1 : ∫⁻ ω in {ω | fits y ω H}, ENNReal.ofReal (V ω - made q ω H - finish q (g H).1 (g H).2 (tries (g H).1 H) (n + 1) ω) ∂μ ≤
        U + price μ y (drill q top) (settle N q V) H (g H) none := by
      rw [price, ← lintegral_add_left mU]
      refine lintegral_mono fun ω => (ENNReal.ofReal_le_ofReal ?_).trans ENNReal.ofReal_add_le
      have h3 : tries (g H).1 H ≤ H.length := by
        rw [← sum_tries (H := H)]; exact Finset.single_le_sum (f := fun i => tries i H) (fun _ _ => Nat.zero_le _) (Finset.mem_univ _)
      linarith [finish_ge h (g H).1 (g H).2.2 h3 hn ω]
    have h2 : ∀ i, ∑' o, lost μ y q V p g n ((i, o) :: H) ≤
        U + (price μ y (drill q top) (settle N q V) H (g H) (some i) + ∑' o, spend μ y (drill q top) (settle N q V) p g n ((i, o) :: H)) := by
      intro i
      refine (tsum_le_tsum fun o => ih ((i, o) :: H) (by simp; omega)).trans ?_
      rw [tsum_add, ← add_assoc]
      refine add_le_add_left ?_ _
      rw [price, ← lintegral_add_left mU, ← split_outcome hy H i]
      refine tsum_le_tsum fun o => lintegral_mono fun ω => (ENNReal.ofReal_le_ofReal (le_of_eq ?_)).trans ENNReal.ofReal_add_le
      simp only [made, List.length_cons, Nat.cast_add, Nat.cast_one]; ring
    calc lost μ y q V p g (n + 1) H ≤ p H none * (U + price μ y (drill q top) (settle N q V) H (g H) none) +
          ∑ i, p H (some i) * (U + (price μ y (drill q top) (settle N q V) H (g H) (some i) + ∑' o, spend μ y (drill q top) (settle N q V) p g n ((i, o) :: H))) :=
          add_le_add (mul_le_mul_right h1 _) (Finset.sum_le_sum fun i _ => mul_le_mul_right (h2 i) _)
      _ = (∑ a, p H a) * U + spend μ y (drill q top) (settle N q V) p g (n + 1) H := by
          rw [spend, Fintype.sum_option, add_mul, Finset.sum_mul]; simp only [mul_add, Finset.sum_add_distrib]; ring
      _ = _ := by rw [hp.one, one_mul]

/-- **Build, test and live by one formula.** Any prior; lines of practice tied together in any way; a practice may show and pay anything. Against any plan `T`
that practises as it likes, may drop a line at any time, and then builds one state and lives by it. -/
theorem build_test_live (hy : ∀ i k, Measurable (y i k)) (hq : ∀ i k, Measurable (q i k)) (ht : Measurable top) (h : Mark N q top V)
    (hp : Fair μ y (drill q top) (settle N q V) p g) (T : Plan I O (I × Fin N)) :
    lost μ y q V p g N [] ≤ (Fintype.card I + 1) * ∫⁻ ω, cost y (drill q top) (settle N q V) ω T (fun _ => 0) ∂μ := by
  have := lost_le hy hq ht h hp N [] (by simp)
  simp only [made, List.length_nil, Nat.cast_zero, zero_mul, sub_zero, ENNReal.ofReal_zero, lintegral_zero, zero_add] at this
  exact this.trans (practise_or_stop hy (fun i k => (ht.sub (hq i k)).ennreal_ofReal) hp N T)

/-! ### Against every agent -/

/-- `n` episodes of any agent, by what it has seen: each a practice of some line or an episode lived by some state. -/
inductive Way (I O : Type*) : ℕ → Type _
  | rest : Way I O 0
  | drill {n : ℕ} (i : I) (next : O → Way I O n) : Way I O (n + 1)
  | live {n : ℕ} (x : I × ℕ) (next : Way I O n) : Way I O (n + 1)

/-- What the agent is paid if line `i` was practised `c i` times. Only a state that was reached can pay. -/
noncomputable def earned (y : I → ℕ → Ω → O) (q : I → ℕ → Ω → ℝ) (ω : Ω) : ∀ {n}, Way I O n → (I → ℕ) → ℝ
  | _, .rest, _ => 0
  | _, .drill i k, c => q i (c i) ω + earned y q ω (k (y i (c i) ω)) fun j => c j + if i = j then 1 else 0
  | _, .live x w, c => (if x.2 < c x.1 then q x.1 x.2 ω else 0) + earned y q ω w c

/-- How many episodes it practises. -/
noncomputable def drills (y : I → ℕ → Ω → O) (ω : Ω) : ∀ {n}, Way I O n → (I → ℕ) → ℕ
  | _, .rest, _ => 0
  | _, .drill i k, c => 1 + drills y ω (k (y i (c i) ω)) fun j => c j + if i = j then 1 else 0
  | _, .live _ w, c => drills y ω w c

/-- Its practices alone, then the best state it reached. `pay o` is the pay read from outcome `o`; `r` is the pay of `x`. -/
noncomputable def first (pay : O → ℝ) (N : ℕ) : ∀ {n}, Way I O n → (I → ℕ) → I × Fin N → ℝ → Plan I O (I × Fin N)
  | _, .rest, _, x, _ => .stop x
  | _, .drill i k, c, x, r => .go i fun o => first pay N (k o) (fun j => c j + if i = j then 1 else 0)
      (if h : r < pay o ∧ c i < N then (i, ⟨c i, h.2⟩) else x) (max r (pay o))
  | _, .live _ w, c, x, r => first pay N w c x r

omit [Fintype I] [MeasurableSpace Ω] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] in
lemma first_cost {pay : O → ℝ} (h : Mark N q top V) (hr : ∀ i k ω, pay (y i k ω) = q i k ω) (ω : Ω) :
    ∀ {n} (w : Way I O n) (c : I → ℕ) (x : I × Fin N) (r L : ℝ) (a l : ℕ), (∀ j, c j ≤ a) → a + l + n = N → (x.2 : ℕ) ≤ a → 0 ≤ r → r ≤ q x.1 x.2 ω →
      (∀ j, ∀ k < c j, q j k ω ≤ r) → L ≤ l * r →
      ∃ s, cost y (drill q top) (settle N q V) ω (first pay N w c x r) c = ENNReal.ofReal s ∧ 0 ≤ s ∧ s + earned y q ω w c + L ≤ V ω + drills y ω w c * top ω
  | _, .rest, c, x, r, L, a, l, _, hN, hx, hr0, hrx, _, hL => by
    refine ⟨_, rfl, sub_nonneg.2 (h.low _ _ ω x.2.2), ?_⟩
    have : (l : ℝ) ≤ (N - (x.2 : ℕ) : ℕ) := by exact_mod_cast (by omega : l ≤ N - (x.2 : ℕ))
    have h1 : (l : ℝ) * r ≤ course N q x.1 x.2 ω := by
      rw [mul_comm, course]; exact (mul_le_mul hrx this (Nat.cast_nonneg _) (hr0.trans hrx)).trans (le_add_of_nonneg_left (Finset.sum_nonneg fun j _ => h.pos _ _ _))
    simp only [earned, drills, Nat.cast_zero, zero_mul]; linarith
  | _, .drill i k, c, x, r, L, a, l, hc, hN, hx, hr0, hrx, hb, hL => by
    have hi : c i < N := (hc i).trans_lt (by omega)
    have h0 := hr i (c i) ω
    obtain ⟨s, h1, h2, h3⟩ := first_cost h hr ω (k (y i (c i) ω)) (fun j => c j + if i = j then 1 else 0)
      (if h : r < pay (y i (c i) ω) ∧ c i < N then (i, ⟨c i, h.2⟩) else x) (max r (pay (y i (c i) ω))) L (a + 1) l
      (fun j => add_le_add (hc j) (by split_ifs <;> simp)) (by omega) (by split_ifs; exacts [(hc i).trans (Nat.le_succ _), hx.trans (Nat.le_succ _)])
      (le_max_of_le_left hr0) (by
        split_ifs with h4
        · rw [max_eq_right h4.1.le]; exact h0.le
        · rw [max_eq_left (not_lt.1 fun h5 => h4 ⟨h5, hi⟩)]; exact hrx)
      (fun j m hm => by
        by_cases h5 : m < c j
        · exact (hb j m h5).trans (le_max_left _ _)
        · by_cases h6 : i = j
          · subst h6; rw [ite_eq_left rfl] at hm
            obtain rfl : m = c i := by omega
            rw [h0]; exact le_max_right _ _
          · rw [ite_eq_right h6] at hm; omega)
      (hL.trans (mul_le_mul_of_nonneg_left (le_max_left _ _) (Nat.cast_nonneg _)))
    have h7 := sub_nonneg.2 (h.le i (c i) ω)
    refine ⟨top ω - q i (c i) ω + s, ?_, add_nonneg h7 h2, ?_⟩
    · rw [first, cost, h1, drill, ← ENNReal.ofReal_add h7 h2]
    · simp only [earned, drills, Nat.cast_add, Nat.cast_one]; linarith
  | _, .live z w, c, x, r, L, a, l, hc, hN, hx, hr0, hrx, hb, hL => by
    obtain ⟨s, h1, h2, h3⟩ := first_cost h hr ω w c x r (L + if z.2 < c z.1 then q z.1 z.2 ω else 0) a (l + 1) hc (by omega) hx hr0 hrx hb (by
      push_cast; split_ifs with h4
      · linarith [hb _ _ h4]
      · linarith)
    exact ⟨s, h1, h2, by simp only [earned, drills]; linarith⟩

/-- **Against every agent that does not go back to a saved state to practise from it again**, the best of these included. `w` mixes practice and living in any order for `N` episodes, and pay is seen without noise. The rule loses at most (lines + 1) times
the loss of `w` plus the best pay of the world for each episode that `w` practised. -/
theorem any_agent [Nonempty I] (hN : 0 < N) {pay : O → ℝ} (hr : ∀ i k ω, pay (y i k ω) = q i k ω)
    (hy : ∀ i k, Measurable (y i k)) (hq : ∀ i k, Measurable (q i k)) (ht : Measurable top) (h : Mark N q top V)
    (hp : Fair μ y (drill q top) (settle N q V) p g) (w : Way I O N) :
    lost μ y q V p g N [] ≤ (Fintype.card I + 1) * ∫⁻ ω, ENNReal.ofReal (V ω - earned y q ω w (fun _ => 0) + drills y ω w (fun _ => 0) * top ω) ∂μ := by
  obtain ⟨i⟩ := ‹Nonempty I›
  refine (build_test_live hy hq ht h hp (first pay N w (fun _ => 0) (i, ⟨0, hN⟩) 0)).trans (mul_le_mul_right (lintegral_mono fun ω => ?_) _)
  obtain ⟨s, h1, -, h3⟩ := first_cost h hr ω w (fun _ => 0) (i, ⟨0, hN⟩) 0 0 0 0 (fun _ => le_rfl) (by omega) (Nat.zero_le _) le_rfl (h.pos _ _ _)
    (fun j k hk => absurd hk (Nat.not_lt_zero _)) (by simp)
  rw [h1]; exact ENNReal.ofReal_le_ofReal (by linarith)

/-- The rule of `build_test_live` exists whenever pay is bounded. -/
theorem rule_exists [Nonempty I] [IsFiniteMeasure μ] (hN : 0 < N) (h : Mark N q top V) {B : ℝ} (hB : ∀ ω, top ω ≤ B) :
    ∃ p g, Fair μ y (drill q top) (settle N q V) p g := by
  have : Nonempty (I × Fin N) := ⟨(Classical.arbitrary I, ⟨0, hN⟩)⟩
  refine fair_exists (B := ENNReal.ofReal (N * B)) ENNReal.ofReal_ne_top (fun i k ω => ENNReal.ofReal_le_ofReal ?_) fun x ω => ENNReal.ofReal_le_ofReal ?_
  · have h1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
    have h2 := (h.pos i k ω).trans (h.le i k ω)
    nlinarith [h.pos i k ω, hB ω, mul_nonneg (sub_nonneg.2 h1) (h2.trans (hB ω))]
  · have h1 := h.high ω
    have h2 : 0 ≤ course N q x.1 x.2 ω := add_nonneg (Finset.sum_nonneg fun j _ => h.pos _ _ _) (mul_nonneg (h.pos x.1 x.2 ω) (Nat.cast_nonneg (α := ℝ) (N - (x.2 : ℕ))))
    have h3 := mul_le_mul_of_nonneg_left (hB ω) (Nat.cast_nonneg (α := ℝ) N)
    linarith

end Life

/-! ### The benchmark is what an agent told the world can make -/

section Told
variable {Ω I O : Type*} {N : ℕ} {q : I → ℕ → Ω → ℝ} {top : Ω → ℝ} {y : I → ℕ → Ω → O}

/-- The most that `N` episodes can pay in world `ω`, over all ways to mix practice and living, building included. -/
noncomputable def told (y : I → ℕ → Ω → O) (q : I → ℕ → Ω → ℝ) (N : ℕ) (ω : Ω) : ℝ := ⨆ w : Way I O N, earned y q ω w fun _ => 0

/-- Practise line `i` for `j` more episodes, then live by its state `K`. -/
def climb (i : I) (K : ℕ) : ∀ n, ℕ → Way I O n
  | 0, _ => .rest
  | n + 1, 0 => .live (i, K) (climb i K n 0)
  | n + 1, j + 1 => .drill i fun _ => climb i K n j

lemma climb_earns (ω : Ω) (i : I) (K : ℕ) : ∀ n j (c : I → ℕ), c i + j = K + 1 → j ≤ n →
    ∑ l ∈ Finset.Ico (c i) K, q i l ω + q i K ω * (n - (j - 1) : ℕ) = earned y q ω (climb (O := O) i K n j) c
  | 0, j, c, hc, hj => by
    obtain rfl : j = 0 := by omega
    rw [Finset.Ico_eq_empty_of_le (by omega)]; simp [climb, earned]
  | n + 1, 0, c, hc, _ => by
    have := climb_earns ω i K n 0 c hc (Nat.zero_le _)
    have h1 : K < c i := by omega
    simp only [climb, earned, h1, ite_true] at this ⊢
    simp only [Nat.zero_sub, Nat.sub_zero, Nat.cast_add, Nat.cast_one] at this ⊢; linarith
  | n + 1, j + 1, c, hc, hj => by
    have := climb_earns ω i K n j (fun l => c l + if i = l then 1 else 0) (by simp; omega) (by omega)
    simp only [climb, earned]
    simp only [ite_true] at this
    rcases j with _ | j
    · obtain rfl : c i = K := by omega
      rw [Finset.Ico_eq_empty_of_le (by omega)] at this
      simp only [Finset.Ico_self, Finset.sum_empty, Nat.zero_sub, Nat.sub_zero, Nat.zero_add, Nat.sub_self, Nat.cast_add, Nat.cast_one] at this ⊢; linarith
    · have e : n + 1 - (j + 1 + 1 - 1) = n - (j + 1 - 1) := by omega
      rw [e, Finset.sum_eq_sum_Ico_succ_bot (by omega : c i < K)]; linarith

lemma earned_le (h0 : ∀ i k ω, 0 ≤ q i k ω) (h1 : ∀ i k ω, q i k ω ≤ top ω) (ω : Ω) (ht : 0 ≤ top ω) :
    ∀ {n} (w : Way I O n) (c : I → ℕ), earned y q ω w c ≤ n * top ω
  | _, .rest, _ => by simp [earned]
  | _, .drill i k, c => by
    have := earned_le h0 h1 ω ht (k (y i (c i) ω)) fun j => c j + if i = j then 1 else 0
    simp only [earned, Nat.cast_add, Nat.cast_one]; linarith [h1 i (c i) ω]
  | _, .live x w, c => by
    have := earned_le h0 h1 ω ht w c
    simp only [earned, Nat.cast_add, Nat.cast_one]; split_ifs <;> linarith [h1 x.1 x.2 ω]

/-- What an agent told the world can make, building included, is a benchmark in the sense of `Mark`. -/
theorem told_mark [Nonempty I] (h0 : ∀ i k ω, 0 ≤ q i k ω) (h1 : ∀ i k ω, q i k ω ≤ top ω) : Mark N q top (told y q N) := by
  have ht : ∀ ω, 0 ≤ top ω := fun ω => (h0 (Classical.arbitrary I) 0 ω).trans (h1 _ _ _)
  refine ⟨h0, h1, fun i k ω hk => ?_, fun ω => ?_⟩
  · have hb : BddAbove (Set.range fun w : Way I O N => earned y q ω w fun _ => 0) := ⟨_, by rintro _ ⟨w, rfl⟩; exact earned_le h0 h1 ω (ht ω) w _⟩
    have := climb_earns (y := y) (q := q) ω i k N (k + 1) (fun _ => 0) (by simp) hk
    rw [Nat.add_sub_cancel, ← Finset.range_eq_Ico] at this
    exact (show course N q i k ω = _ from this).le.trans (le_ciSup hb (climb i k N (k + 1)))
  · have : Nonempty (Way I O N) := ⟨climb (Classical.arbitrary I) 0 N 0⟩
    exact ciSup_le fun w => earned_le h0 h1 ω (ht ω) w _

end Told

/-! ### Cheap tests of dear skills -/

section Probes
variable {K M N : ℕ}

/-- `K` skills that pay nothing for `M` practices, and `K` probes. Skill `ω` is the good one: it then pays 1, and its probe pays a tenth at once. -/
noncomputable def pays (M : ℕ) : Fin K ⊕ Fin K → ℕ → Fin K → ℝ
  | .inl i, k, ω => if M ≤ k ∧ i = ω then 1 else 0
  | .inr j, _, ω => if j = ω then 1 / 10 else 0

/-- What is shown: whether there was pay. -/
noncomputable def shown (M : ℕ) : Fin K ⊕ Fin K → ℕ → Fin K → Bool
  | .inl i, k, ω => decide (M ≤ k ∧ i = ω)
  | .inr j, _, ω => decide (j = ω)

lemma probes_mark (h : 10 * M ≤ 9 * N) : Mark N (pays (K := K) M) (fun _ => 1) fun _ => (N : ℝ) - M := by
  have h' : 10 * (M : ℝ) ≤ 9 * N := by exact_mod_cast h
  have h0 : ∀ i k ω, 0 ≤ pays (K := K) M i k ω := fun i k ω => by rcases i with i | i <;> simp only [pays] <;> split_ifs <;> norm_num
  refine ⟨h0, fun i k ω => by rcases i with i | i <;> simp only [pays] <;> split_ifs <;> norm_num, fun i k ω hk => ?_, fun ω => by simp⟩
  have hk' : (k : ℝ) ≤ N := by exact_mod_cast hk.le
  rw [course, Nat.cast_sub hk.le]
  rcases i with i | i
  · by_cases hM : M ≤ k
    · have h1 : ∑ j ∈ Finset.range k, pays M (.inl i) j ω ≤ (k : ℝ) - M := by
        rw [Finset.range_eq_Ico, ← Finset.sum_Ico_consecutive _ (Nat.zero_le M) hM,
          Finset.sum_eq_zero (s := Finset.Ico 0 M) fun j hj => by simp [pays, not_le.2 (Finset.mem_Ico.1 hj).2], zero_add]
        refine (Finset.sum_le_card_nsmul _ _ 1 fun j _ => by simp only [pays]; split_ifs <;> norm_num).trans (le_of_eq ?_)
        rw [nsmul_eq_mul, Nat.card_Ico, Nat.cast_sub hM, mul_one]
      have h2 : pays M (.inl i) k ω ≤ 1 := by simp only [pays]; split_ifs <;> norm_num
      nlinarith [mul_le_mul_of_nonneg_right h2 (sub_nonneg.2 hk')]
    · rw [Finset.sum_eq_zero fun j hj => by simp [pays, not_le.2 ((Finset.mem_range.1 hj).trans (not_le.1 hM))]]
      simp only [pays, hM, false_and, ite_false]; linarith
  · simp only [pays, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    split_ifs <;> linarith

/-- Try the probes in a list, then build the skill whose probe paid. -/
noncomputable def ask (h : M < N) : List (Fin K) → Fin K → Plan (Fin K ⊕ Fin K) Bool ((Fin K ⊕ Fin K) × Fin N)
  | [], x => .stop (.inl x, ⟨M, h⟩)
  | j :: l, x => .go (.inr j) fun o => ask h l (if o then j else x)

lemma ask_cost (h : M < N) (ω : Fin K) : ∀ (l : List (Fin K)) (x : Fin K) c, (ω ∈ l ∨ x = ω) →
    cost (shown M) (drill (pays M) fun _ => 1) (settle N (pays M) fun _ => (N : ℝ) - M) ω (ask h l x) c ≤ l.length
  | [], x, c, hx => by
    obtain rfl : x = ω := by simpa using hx
    have : course N (pays M) (.inl x) M x = (N : ℝ) - M := by
      rw [course, Finset.sum_eq_zero fun j hj => by simp [pays, Finset.mem_range.1 hj], Nat.cast_sub h.le]; simp [pays]
    simp [ask, cost, settle, this]
  | j :: l, x, c, hx => by
    have h1 : drill (pays M) (fun _ => 1) (Sum.inr j) (c (.inr j)) ω ≤ 1 := by
      rw [drill, ← ENNReal.ofReal_one]; refine ENNReal.ofReal_le_ofReal ?_
      simp only [pays]; split_ifs <;> norm_num
    have h2 := ask_cost h ω l (if j = ω then j else x) (fun i => c i + if Sum.inr j = i then 1 else 0) (by
      by_cases hj : j = ω
      · simp [hj]
      · rcases hx with hx | hx
        · exact .inl ((List.mem_cons.1 hx).resolve_left fun e => hj e.symm)
        · simp [hj, hx])
    simp only [ask, cost, shown, decide_eq_true_eq, List.length_cons, Nat.cast_add, Nat.cast_one]
    rw [add_comm (l.length : ℝ≥0∞)]; exact add_le_add h1 (by convert h2)

/-- **The rule finds the good skill by its probes.** It loses at most `(2 K + 1) K` against an agent that is told which skill is good, however long
building takes and however long the life is. A rule that counts only what an act promises builds skill after skill, `M` episodes each. -/
theorem probes_found (h : 10 * M ≤ 9 * N) (hM : M < N) (μ : Measure (Fin K)) [IsProbabilityMeasure μ]
    {p : List ((Fin K ⊕ Fin K) × Bool) → Option (Fin K ⊕ Fin K) → ℝ≥0∞} {g : List ((Fin K ⊕ Fin K) × Bool) → (Fin K ⊕ Fin K) × Fin N}
    (hp : Fair μ (shown M) (drill (pays M) fun _ => 1) (settle N (pays M) fun _ => (N : ℝ) - M) p g) :
    lost μ (shown M) (pays M) (fun _ => (N : ℝ) - M) p g N [] ≤ (2 * K + 1) * K := by
  obtain ⟨x⟩ : Nonempty (Fin K) := by
    by_contra h0; rw [not_nonempty_iff] at h0
    have := measure_univ (μ := μ); rw [Set.univ_eq_empty_iff.2 h0, measure_empty] at this; exact zero_ne_one this
  refine (build_test_live (fun _ _ => measurable_of_finite _) (fun _ _ => measurable_of_finite _) measurable_const (probes_mark h) hp
    (ask hM (List.finRange K) x)).trans ?_
  have h1 : ∫⁻ ω, cost (shown M) (drill (pays M) fun _ => 1) (settle N (pays M) fun _ => (N : ℝ) - M) ω (ask hM (List.finRange K) x) (fun _ => 0) ∂μ ≤ K := by
    refine (lintegral_mono fun ω => ask_cost hM ω _ x _ (.inl (List.mem_finRange ω))).trans ?_
    rw [lintegral_const, measure_univ, mul_one, List.length_finRange]
  have h2 : (Fintype.card (Fin K ⊕ Fin K) : ℝ≥0∞) = 2 * K := by simp [two_mul]
  rw [h2]; exact mul_le_mul_right h1 _

end Probes

end Build
end Bamdp

#print axioms Bamdp.Build.practise_or_stop
#print axioms Bamdp.Build.fair_exists
#print axioms Bamdp.Build.build_test_live
#print axioms Bamdp.Build.any_agent
#print axioms Bamdp.Build.rule_exists
#print axioms Bamdp.Build.told_mark
#print axioms Bamdp.Build.probes_found
