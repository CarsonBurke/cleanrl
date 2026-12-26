import BamdpOneEquation

/-!
# A reading of `BamdpOneEquation`

The theorems are true as written. What follows is where the words say more or less than they do.

**The law is no obstacle** (`a_program`). A critic there is a function of the law of world and state, which the agent doesn't see. But that law goes from episode to episode without chance, so for a given body, first belief and blank start it is one list, known before the life. The agent is then a table: for each `m` a way by the state and a write by the state and what was shown. What stays open is a critic that is a function of the state, or one table for all `m`.

**The equation isn't needed for that much** (`restart`). Rules made for `1, 2, 4, …` episodes, each time begun blank, lose at most `1 + log₂ N` times what any agent on the same states does. `near_states` has `3 (1 + 2 (1 + log N))`. So the bound shows that the equation does no harm, not that it helps.

**The sum of `gives` is a price along one agent's own life, not the price of the memory** (`astray`). With one bit, whoever goes by the whole record's critic loses three eighths in each episode for ever; on the same bit another loses 20 in all. The bound above and the one below speak of the same sum only for one and the same agent.

**`Enough` is asked for more than is used** (`enough_on_life`): one life on the states is enough, with the clock begun at `N - 1`. And a state that can take in all it is shown always passes (`holds_all`), so with all writes allowed it says something of finitely many states only.

**A blank start is needed** (`knows`). Where the state knows something at the start that can't be asked again, every agent that goes by any solution of the equation may write over it and lose six in each episode for ever, where another on the same state loses 96 in all. What does hold from any start is the bound beside agents from the blank start (`any_start`).

**`both` holds with `α + ε + κ < 1`** (`both_once`), the log with `2 / (1 - α)` for `2`.

Not here: whether any `Enough` with `η < 1` holds for finitely many states and clues that are noisy; that `α + ε + κ < 1` is the least; how a critic is found.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneEquation
open OneLineMemory
namespace Checks

section Any
universe v
variable {W U : Type*} {O S H : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace H]
variable {B : Body W U O} {G : Set (Rule (S × O) S)} {act act' : ℕ → Rule S U} {wr wr' : ℕ → Rule (S × O) S} {z : ℕ → ℝ≥0∞} {C : Says W S} {η r s : ℝ≥0} {π : Measure W} {s₀ : S}

/-! ### The law sits in the program -/

/-- **The agent is a list of rules**, fixed before its life: for each `m` a way by the state alone and a write by the state and what was shown. One list for every `N` and every rival. No law is held or seen in the life; the body and the first belief `π` are in the program, as in any planned agent. -/
theorem a_program (B : Body W U O) [IsProbabilityMeasure (blank π s₀)] [Nonempty (Rule S U)] (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hz : ∀ m, 0 < z m) :
    ∃ (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S), (∀ m, wr m ∈ G) ∧ ∀ (N : ℕ) (act' : ℕ → Rule S U) (wr' : ℕ → Rule (S × O) S), (∀ m, wr' m ∈ G) →
      loses B (blank π s₀) act wr N ≤ (1 + (2 : ℝ≥0) * logs N) * (3 * loses B (blank π s₀) act' wr' N) + ∑ m ∈ range N, (z m + z m) := by
  obtain ⟨C, hC⟩ := solution B (G := G) ⟨_, hk⟩
  obtain ⟨act, wr, h⟩ := agent_exists B G C ⟨_, hk⟩ hz (blank π s₀)
  exact ⟨act, wr, fun m => (h m).1, fun N act' wr' hw' => near_states hk ha hC hz h hw' N⟩

/-- To begin anew from any place is to begin blank. -/
lemma fresh [IsProbabilityMeasure (blank π s₀)] {ν : Measure (W × S)} [IsProbabilityMeasure ν] (hν : ν.map Prod.fst = π) (u : Rule S U) (g : Rule (S × O) S) :
    lacks B ν (u.after ⟨fun _ => s₀, measurable_const⟩) = lacks B (blank π s₀) u ∧ left (told B ν (u.after ⟨fun _ => s₀, measurable_const⟩)) (asIf s₀ g) = left (told B (blank π s₀) u) g := by
  let c : Rule S S := ⟨fun _ => s₀, measurable_const⟩
  constructor
  · rw [← forget_all hν, lacks_left]
  · have h1 : told B (blank π s₀) u = left (told B ν (u.after c)) ⟨Prod.map c.1 id, c.2.prodMap measurable_id⟩ := by
      rw [← told_left]; congr 1; exact (forget_all hν s₀).symm
    rw [h1]; unfold left; rw [Measure.map_map (left_meas _) (left_meas _)]; rfl

def stage (n : ℕ) : ℕ := Nat.log 2 (n + 1)
def into (n : ℕ) : ℕ := n + 1 - 2 ^ stage n

lemma stage_is {e i : ℕ} (hi : i < 2 ^ e) : stage (2 ^ e - 1 + i) = e ∧ into (2 ^ e - 1 + i) = i := by
  have p : 0 < 2 ^ e := by positivity
  have hn : 2 ^ e - 1 + i + 1 = 2 ^ e + i := by omega
  have : stage (2 ^ e - 1 + i) = e := by rw [stage, hn]; exact (Nat.log_eq_iff (Or.inr ⟨by norm_num, by positivity⟩)).2 ⟨by omega, by rw [pow_succ]; omega⟩
  exact ⟨this, by rw [into, this]; omega⟩

lemma by_stages (c : ℕ → ℝ≥0∞) (m : ℕ) : ∑ n ∈ range (2 ^ m - 1), c n = ∑ e ∈ range m, ∑ i ∈ range (2 ^ e), c (2 ^ e - 1 + i) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have p : 0 < 2 ^ m := by positivity
    rw [sum_range_succ, ← ih, ← sum_range_add]; congr 2; rw [pow_succ]; omega

/-- **No equation is needed for as much.** For `1, 2, 4, …` episodes at a time go by rules made for just so many from the blank start, and then begin blank. That loses at most `1 + log₂ N` times what any agent on the same states does: less than `near_states` says of the equation, for every `N`, and `N` isn't told. -/
theorem restart (B : Body W U O) [IsProbabilityMeasure (blank π s₀)] [Nonempty (Rule S U)] (hG : G.Nonempty) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hz : ∀ m, 0 < z m) :
    ∃ (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S), (∀ m, wr m ∈ G) ∧ ∀ (N : ℕ) (act' : ℕ → Rule S U) (wr' : ℕ → Rule (S × O) S), (∀ m, wr' m ∈ G) →
      loses B (blank π s₀) act wr N ≤ (Nat.log 2 N + 1 : ℕ) * loses B (blank π s₀) act' wr' N + ∑ e ∈ range (Nat.log 2 N + 1), z e := by
  have pick : ∀ e : ℕ, ∃ x : (ℕ → Rule S U) × (ℕ → G), ∀ y : (ℕ → Rule S U) × (ℕ → G), loses B (blank π s₀) x.1 (fun m => (x.2 m).1) (2 ^ e) ≤ loses B (blank π s₀) y.1 (fun m => (y.2 m).1) (2 ^ e) + z e := fun e => by
    have : Nonempty G := hG.to_subtype
    set c : (ℕ → Rule S U) × (ℕ → G) → ℝ≥0∞ := fun x => loses B (blank π s₀) x.1 (fun m => (x.2 m).1) (2 ^ e) with hc
    rcases eq_or_ne (⨅ x, c x) ⊤ with t | t
    · exact ⟨Classical.arbitrary _, fun y => by have := iInf_eq_top.1 t y; simp only [hc] at this; rw [this]; simp⟩
    · obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t (hz e).ne')
      exact ⟨x, fun y => hx.le.trans (add_le_add_left (iInf_le c y) _)⟩
  choose F hF using pick
  let c : Rule S S := ⟨fun _ => s₀, measurable_const⟩
  let act : ℕ → Rule S U := fun m => if into m = 0 then ((F (stage m)).1 0).after c else (F (stage m)).1 (into m)
  let wr : ℕ → Rule (S × O) S := fun m => if into m = 0 then asIf s₀ ((F (stage m)).2 0).1 else ((F (stage m)).2 (into m)).1
  have run : ∀ e i, i < 2 ^ e → lacks B (lived B (blank π s₀) act wr (2 ^ e - 1 + i)) (act (2 ^ e - 1 + i)) = lacks B (lived B (blank π s₀) (F e).1 (fun m => ((F e).2 m).1) i) ((F e).1 i) ∧
      lived B (blank π s₀) act wr (2 ^ e - 1 + (i + 1)) = lived B (blank π s₀) (F e).1 (fun m => ((F e).2 m).1) (i + 1) := fun e i => by
    induction i with
    | zero =>
      intro hi
      obtain ⟨h1, h2⟩ := stage_is hi
      have h := fresh (B := B) (s₀ := s₀) (lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀) (2 ^ e - 1 + 0)) ((F e).1 0) ((F e).2 0).1
      have a : act (2 ^ e - 1 + 0) = ((F e).1 0).after c := by simp only [act, h1, h2, ite_true]
      have b : wr (2 ^ e - 1 + 0) = asIf s₀ ((F e).2 0).1 := by simp only [wr, h1, h2, ite_true]
      refine ⟨by rw [a]; exact h.1, ?_⟩
      change left (told B (lived B (blank π s₀) act wr (2 ^ e - 1 + 0)) (act (2 ^ e - 1 + 0))) (wr (2 ^ e - 1 + 0)) = _
      rw [a, b]; exact h.2
    | succ i ih =>
      intro hi
      obtain ⟨h1, h2⟩ := stage_is hi
      have k := (ih (by omega)).2
      have a : act (2 ^ e - 1 + (i + 1)) = (F e).1 (i + 1) := by simp only [act, h1, h2]; rfl
      have b : wr (2 ^ e - 1 + (i + 1)) = ((F e).2 (i + 1)).1 := by simp only [wr, h1, h2]; rfl
      refine ⟨by rw [a]; simp only [k], ?_⟩
      rw [← add_assoc, lived, a, b]; simp only [k]; rfl
  refine ⟨act, wr, fun m => ?_, fun N act' wr' hw' => ?_⟩
  · simp only [wr]; split_ifs
    · exact ha _ ((F (stage m)).2 0).2
    · exact ((F (stage m)).2 (into m)).2
  · rcases N.eq_zero_or_pos with rfl | hN
    · simp [loses]
    have hN1 : N ≤ 2 ^ (Nat.log 2 N + 1) - 1 := by have := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) N; omega
    calc loses B (blank π s₀) act wr N ≤ ∑ n ∈ range (2 ^ (Nat.log 2 N + 1) - 1), lacks B (lived B (blank π s₀) act wr n) (act n) := sum_le_sum_of_subset (range_mono hN1)
      _ = ∑ e ∈ range (Nat.log 2 N + 1), ∑ i ∈ range (2 ^ e), lacks B (lived B (blank π s₀) act wr (2 ^ e - 1 + i)) (act (2 ^ e - 1 + i)) := by_stages _ _
      _ = ∑ e ∈ range (Nat.log 2 N + 1), loses B (blank π s₀) (F e).1 (fun m => ((F e).2 m).1) (2 ^ e) := sum_congr rfl fun e _ => sum_congr rfl fun i hi => (run e i (mem_range.1 hi)).1
      _ ≤ ∑ e ∈ range (Nat.log 2 N + 1), (loses B (blank π s₀) act' wr' N + z e) := sum_le_sum fun e he => (hF e (act', fun m => ⟨wr' m, hw' m⟩)).trans (add_le_add (sum_le_sum_of_subset (range_mono ((Nat.pow_le_pow_right (by norm_num) (by have := mem_range.1 he; omega)).trans (Nat.pow_log_le_self 2 hN.ne')))) le_rfl)
      _ = _ := by rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]

/-! ### Any start -/

/-- **From a start that knows something the bound stands against rivals from the blank start.** So what is lost by asking for a blank start is only the credit for what is known. -/
theorem any_start {μ : Measure (W × S)} [IsProbabilityMeasure μ] [IsProbabilityMeasure (blank π s₀)] (hμ : μ.map Prod.fst = π) (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hC : Solves B G C) (hz : ∀ m, 0 < z m)
    (h : Goes B G C z μ act wr) (hw' : ∀ m, wr' m ∈ G) (fin : cert B (blank π s₀) ≠ ⊤) (N : ℕ) :
    loses B μ act wr N ≤ (1 + (2 : ℝ≥0) * logs N) * (3 * loses B (blank π s₀) act' wr' N) + ∑ m ∈ range N, 2 * z m := by
  have hG : G.Nonempty := ⟨keep, hk⟩
  have b1 := best_loses (B := B) (μ := blank π s₀) (act := act') hw' N
  have hw := fun m => (h m).1
  have w := lived_world (B := B) (act := act) (wr := wr) hμ
  have hs : ∀ m < N, (states B G).Short (asPlay C) 2 0 (z m) m (place B μ act wr m) := fun m _ => by
    have h1 := Play.solves_sound (states_stays hk) (solves_play hG hC) m (place B μ act wr m)
    set J := ⨅ a, (states B G).cost (place B μ act wr m) a + asPlay C (m + 1) ((states B G).next (place B μ act wr m) a) with hJ
    rcases eq_or_ne J ⊤ with t | t
    · rw [t] at h1
      exact ⟨(act m, ⟨wr m, hw m⟩), le_top.trans (h1.trans (le_self_add.trans le_self_add))⟩
    · obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right t (hz m).ne')
      exact ⟨x, by simp only [ENNReal.coe_zero, zero_mul, add_zero]; exact hx.le.trans (add_le_add h1 le_rfl)⟩
  have := Play.by_critic (s := 1) (goes_play hw h) (by simp) (N := N) (fun m _ => by rw [states_least hG]; exact ne_top_of_le_ne_top fin (full_blank (w m) 0).1) hs
    (V := 3 * loses B (blank π s₀) act' wr' N) fun m hm => (Play.le_best (solves_play hG hC) m _).trans (mul_le_mul_right ((states_blank ha (w m) _).trans ((Play.best_mono (Q := states B G) _ (Nat.succ_le_of_lt hm)).trans b1)) _)
  simp only [ENNReal.coe_zero, add_zero, mul_zero, one_mul, ENNReal.coe_one] at this
  exact this.trans (add_le_add le_rfl (le_of_eq (sum_congr rfl fun m _ => by ring)))

/-! ### What `Enough` is used for -/

/-- **One life is enough.** Not every law of world and state need be good to go on from. For the bound of `enough` at `N` it does if there is ONE agent on the states, from the blank start and with the clock begun at `N - 1`, whose own `N` ways and writes come to hardly more than the critic for the whole record says. The factor is the same, with `r` for `2 + r`. -/
theorem enough_on_life [IsProbabilityMeasure (blank π s₀)] (h1 : η + s ≤ 1) (s0 : 0 < s) (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hC : Solves B G C) (hz : ∀ m, 0 < z m) (h : Goes B G C z (blank π s₀) act wr) {n : ℕ} (hw' : ∀ m, wr' m ∈ G) (fin : cert B (blank π s₀) ≠ ⊤)
    (one : ∀ j < n + 1, lacks B (lived B (blank π s₀) act' wr' j) (act' j) + critic B (n + j + 1) (lived B (blank π s₀) act' wr' (j + 1)) ≤ (1 + r * ((n + j + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B (n + j) (lived B (blank π s₀) act' wr' j) + η * cert B (lived B (blank π s₀) act' wr' j)) :
    loses B (blank π s₀) act wr (n + 1) ≤ (1 + (2 : ℝ≥0) * logs (n + 1)) * ((s : ℝ≥0∞)⁻¹ * (9 * ENNReal.ofReal (Real.exp r))) * full B (n + 1) (blank π s₀) + ∑ m ∈ range (n + 1), (z m + z m) := by
  have s0' : (s : ℝ≥0∞) ≠ 0 := by exact_mod_cast s0.ne'
  set c : ℝ≥0∞ := 1 + r * ((n + 1 : ℕ) : ℝ≥0∞)⁻¹ with hc
  have c1 : 1 ≤ c := le_self_add
  have w := lived_world (B := B) (act := act') (wr := wr') (blank_fst π s₀)
  have key : ∀ j ≤ n + 1, s * loses B (blank π s₀) act' wr' j + critic B (n + j) (lived B (blank π s₀) act' wr' j) ≤ c ^ j * critic B n (blank π s₀) := fun j => by
    induction j with
    | zero => intro _; simp [loses, lived]
    | succ j ih =>
      intro hj
      have a := shave (s := s) (κ := η) (ne_top_of_le_ne_top fin (full_blank (w j) 0).1) (iInf_le _ (act' j)) h1 (one j (by omega))
      have b : (1 + r * ((n + j + 1 : ℕ) : ℝ≥0∞)⁻¹) * critic B (n + j) (lived B (blank π s₀) act' wr' j) ≤ c * critic B (n + j) (lived B (blank π s₀) act' wr' j) := by
        rw [hc]; gcongr; omega
      rw [loses, sum_range_succ, ← loses, pow_succ', mul_assoc]
      calc _ = s * loses B (blank π s₀) act' wr' j + (s * lacks B (lived B (blank π s₀) act' wr' j) (act' j) + critic B (n + j + 1) (lived B (blank π s₀) act' wr' (j + 1))) := by rw [mul_add, add_assoc]; rfl
        _ ≤ c * (s * loses B (blank π s₀) act' wr' j) + c * critic B (n + j) (lived B (blank π s₀) act' wr' j) := add_le_add (le_mul_of_one_le_left' c1) (a.trans b)
        _ = c * (s * loses B (blank π s₀) act' wr' j + critic B (n + j) (lived B (blank π s₀) act' wr' j)) := by ring
        _ ≤ _ := mul_le_mul_right (ih (by omega)) _
  have k1 : s * loses B (blank π s₀) act' wr' (n + 1) ≤ ENNReal.ofReal (Real.exp r) * (3 * full B (n + 1) (blank π s₀)) :=
    (le_self_add.trans (key (n + 1) le_rfl)).trans (mul_le_mul' (pow_part r n.succ_pos le_rfl) (critic_full n _).2)
  have k2 : loses B (blank π s₀) act' wr' (n + 1) ≤ (s : ℝ≥0∞)⁻¹ * (ENNReal.ofReal (Real.exp r) * (3 * full B (n + 1) (blank π s₀))) := by
    calc _ = (s : ℝ≥0∞)⁻¹ * (s * loses B (blank π s₀) act' wr' (n + 1)) := by rw [← mul_assoc, ENNReal.inv_mul_cancel s0' ENNReal.coe_ne_top, one_mul]
      _ ≤ _ := mul_le_mul_right k1 _
  refine (near_states hk ha hC hz h hw' (n + 1)).trans (add_le_add ((mul_le_mul_right (mul_le_mul_right k2 _) _).trans (le_of_eq ?_)) le_rfl)
  ring

/-- **A state that can take in all it is shown is enough at every law**, whatever the body: nothing is given away. So with all writes allowed any endless state passes where what is shown can be counted, and any real number: `Enough` says something of the writes one has, or of finitely many states. -/
theorem holds_all {g : Rule (S × O) S} (hg : g ∈ G) (back : Rule S (S × O)) (hb : ∀ x, back.1 (g.1 x) = x) (m : ℕ) (ν : Measure (W × S)) [IsProbabilityMeasure ν] : gives B G m ν = 0 :=
  le_antisymm (gives_le fun u => ⟨g, hg, by
    refine (critic_left (m + 1) _ back).trans (le_of_eq ?_)
    rw [add_zero]
    refine critic_congr ?_ _
    rw [left, left, Measure.map_map (left_meas _) (left_meas _)]
    have : (fun x : W × S => (x.1, back.1 x.2)) ∘ (fun x : W × (S × O) => (x.1, g.1 x.2)) = id := funext fun x => Prod.ext rfl (hb x.2)
    rw [this, Measure.map_id]⟩) zero_le
end Any


section Sharper
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable {B : Body W U O} {G : Set (Rule (S × O) S)} {act : ℕ → Rule S U} {wr : ℕ → Rule (S × O) S} {z b : ℕ → ℝ≥0∞} {C : Says W S} {s κ α ε : ℝ≥0}

/-- A critic too low by a share `α < 1` of `cert` is no lower than the share `1 - α` of it. -/
lemma not_low {c w x : ℝ≥0∞} (hc : c ≠ ⊤) (cw : c ≤ w) (a1 : α < 1) (h : w ≤ x + α * c) : c ≤ ((1 - α)⁻¹ : ℝ≥0) * x := by
  have b0 : (1 - α : ℝ≥0) ≠ 0 := (tsub_pos_of_lt a1).ne'
  have h1 : ((1 - α : ℝ≥0) : ℝ≥0∞) * c ≤ x := by
    refine (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top (ENNReal.coe_ne_top (r := α)) hc)).1 ?_
    rw [← add_mul, ← ENNReal.coe_add, tsub_add_cancel_of_le a1.le, ENNReal.coe_one, one_mul]
    exact cw.trans h
  calc c = ((1 - α)⁻¹ : ℝ≥0) * (((1 - α : ℝ≥0) : ℝ≥0∞) * c) := by rw [← mul_assoc, ← ENNReal.coe_mul, inv_mul_cancel₀ b0, ENNReal.coe_one, one_mul]
    _ ≤ _ := mul_le_mul_right h1 _

/-- **`α` counts once and not three times**: `α + ε + κ < 1` is enough in `both`. Two of the three were for the part `2 / (m + 1)`, and that goes into the log, with `2 / (1 - α)` for `2`. -/
theorem both_once {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (h1 : α + ε + κ + s ≤ 1) (a1 : α < 1)
    (h : Goes B G C z (blank π s₀) act wr) {N : ℕ} (hN : 0 < N)
    (low : ∀ m < N, critic B m (lived B (blank π s₀) act wr m) ≤ C m (lived B (blank π s₀) act wr m) + α * cert B (lived B (blank π s₀) act wr m))
    (high : ∀ m < N, C m (lived B (blank π s₀) act wr m) ≤ critic B m (lived B (blank π s₀) act wr m) + ε * cert B (lived B (blank π s₀) act wr m))
    (some : ∀ m < N, ∃ u, ∃ g ∈ G, lacks B (lived B (blank π s₀) act wr m) u + critic B (m + 1) (left (told B (lived B (blank π s₀) act wr m) u) g) ≤ (⨅ u, lacks B (lived B (blank π s₀) act wr m) u + critic B (m + 1) (told B (lived B (blank π s₀) act wr m) u)) + κ * cert B (lived B (blank π s₀) act wr m) + b m
      ∧ cert B (left (told B (lived B (blank π s₀) act wr m) u) g) ≤ cert B (lived B (blank π s₀) act wr m)
      ∧ C (m + 1) (left (told B (lived B (blank π s₀) act wr m) u) g) ≤ critic B (m + 1) (left (told B (lived B (blank π s₀) act wr m) u) g) + ε * cert B (left (told B (lived B (blank π s₀) act wr m) u) g)) :
    s * loses B (blank π s₀) act wr N ≤ (3 + ε) * (1 + (2 * (1 - α)⁻¹ : ℝ≥0) * logs N) * full B N (blank π s₀) + ∑ m ∈ range N, (b m + z m) := by
  refine without hN (by simp) fun t => ?_
  have hw := fun m => (h m).1
  have hG : G.Nonempty := ⟨_, hw 0⟩
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  have hs : ∀ m < N, (states B G).Short (asPlay C) (2 * (1 - α)⁻¹) (α + ε + κ) (b m) m (place B (blank π s₀) act wr m) := fun m hm => by
    obtain ⟨u, g, hg, a1', a2, a3⟩ := some m hm
    have l1 := low m hm
    have so := critic_sound (B := B) m (lived B (blank π s₀) act wr m)
    have cc := not_low (ne_top_of_le_ne_top t (full_blank (w m) 0).1) ((cert_full _).trans ((full_up _ (Nat.succ_le_succ (Nat.zero_le m))).trans (critic_full m _).1)) a1 l1
    refine ⟨(u, ⟨g, hg⟩), ?_⟩
    rw [states_least hG]
    set ν := lived B (blank π s₀) act wr m with hν
    set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ with hi
    have fac : (2 : ℝ≥0∞) + 2 * α * ((1 - α)⁻¹ : ℝ≥0) = ((2 * (1 - α)⁻¹ : ℝ≥0) : ℝ≥0∞) := by
      have b0 : (1 - α : ℝ≥0) ≠ 0 := (tsub_pos_of_lt a1).ne'
      have : (2 : ℝ≥0) + 2 * α * (1 - α)⁻¹ = 2 * (1 - α)⁻¹ := by
        calc _ = 2 * ((1 - α) * (1 - α)⁻¹) + 2 * α * (1 - α)⁻¹ := by rw [mul_inv_cancel₀ b0, mul_one]
          _ = 2 * ((1 - α) + α) * (1 - α)⁻¹ := by ring
          _ = _ := by rw [tsub_add_cancel_of_le a1.le, mul_one]
      exact_mod_cast this
    change lacks B ν u + C (m + 1) (left (told B ν u) g) ≤ (1 + ((2 * (1 - α)⁻¹ : ℝ≥0) : ℝ≥0∞) * i) * C m ν + ((α + ε + κ : ℝ≥0) : ℝ≥0∞) * cert B ν + b m
    calc _ ≤ lacks B ν u + (critic B (m + 1) (left (told B ν u) g) + ε * cert B ν) := by gcongr; exact a3.trans (by gcongr)
      _ = (lacks B ν u + critic B (m + 1) (left (told B ν u) g)) + ε * cert B ν := by ring
      _ ≤ ((1 + ((2 : ℝ≥0) : ℝ≥0∞) * i) * (C m ν + α * cert B ν) + κ * cert B ν + b m) + ε * cert B ν := by
          refine add_le_add (a1'.trans (add_le_add (add_le_add (so.trans (mul_le_mul_right l1 _)) le_rfl) le_rfl)) le_rfl
      _ = (1 + 2 * i) * C m ν + 2 * i * α * cert B ν + (α + κ + ε) * cert B ν + b m := by push_cast; ring
      _ ≤ (1 + 2 * i) * C m ν + 2 * i * α * (((1 - α)⁻¹ : ℝ≥0) * C m ν) + (α + κ + ε) * cert B ν + b m := by gcongr
      _ = (1 + (2 + 2 * α * ((1 - α)⁻¹ : ℝ≥0)) * i) * C m ν + (α + κ + ε) * cert B ν + b m := by ring
      _ = _ := by rw [fac]; push_cast; ring
  have := Play.by_critic (η := α + ε + κ) (s := s) (goes_play hw h) (by simpa using h1) (N := N) (fun m _ => by rw [states_least hG]; exact ne_top_of_le_ne_top t (full_blank (w m) 0).1) hs (V := (3 + ε) * full B N (blank π s₀)) fun m hm => by
    refine (high m hm).trans ?_
    rw [add_mul]
    refine add_le_add (critic_blank (w m) hm) (mul_le_mul_right ((full_blank (w m) 0).1.trans ((cert_full _).trans (full_up _ hN))) _)
  simp only [ENNReal.coe_zero, add_zero, mul_zero, one_mul] at this
  refine this.trans (le_of_eq ?_)
  congr 1
  ring
end Sharper

/-! ### Bodies that can be counted out -/

section Counted
variable {W U O S S' : Type} [Fintype W] [Nonempty W] [MeasurableSpace W] [DiscreteMeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [MeasurableSpace S'] [DiscreteMeasurableSpace (W × U)]

/-- Losses in whole numbers, and what is shown without chance. -/
noncomputable def counted (loss : W × U → ℕ) (see : W × U → O) : Body W U O where
  lack x := loss x
  meas := Measurable.of_discrete
  see := Kernel.deterministic see Measurable.of_discrete
  one := inferInstance

variable (W) in
/-- Every world alike. -/
noncomputable def even : Measure W := (Fintype.card W : ℝ≥0∞)⁻¹ • ∑ w, Measure.dirac w

lemma lint_even (F : W → ℝ≥0∞) : ∫⁻ w, F w ∂even W = (Fintype.card W : ℝ≥0∞)⁻¹ * ∑ w, F w := by
  rw [even, lintegral_smul_measure, lintegral_finsetSum_measure]; simp only [lintegral_dirac, smul_eq_mul]

instance : IsProbabilityMeasure (even W) := ⟨by
  have := lint_even (W := W) fun _ => 1
  rw [lintegral_one] at this
  rw [this]; simp only [sum_const, card_univ, nsmul_eq_mul, mul_one]
  exact ENNReal.inv_mul_cancel (by simp [Fintype.card_ne_zero]) (ENNReal.natCast_ne_top _)⟩

/-- The world, and a state that is some function of it. -/
noncomputable def held (f : W → S) : Measure (W × S) := (even W).map fun w => (w, f w)
lemma held_meas (f : W → S) : Measurable fun w => (w, f w) := Measurable.of_discrete
instance (f : W → S) : IsProbabilityMeasure (held f) := (Measure.isProbabilityMeasure_map_iff (held_meas f).aemeasurable).2 inferInstance
lemma held_fst (f : W → S) : (held f).map Prod.fst = even W := by
  rw [held, Measure.map_map measurable_fst (held_meas f)]; exact Measure.map_id

variable {loss : W × U → ℕ} {see : W × U → O}

lemma held_told (f : W → S) (u : Rule S U) : told (counted loss see) (held f) u = held fun w => (f w, see (w, u.1 (f w))) := by
  refine Measure.ext_of_lintegral _ fun F hF => ?_
  have hs : Measurable see := Measurable.of_discrete
  have e : ∀ x : W × S, ∫⁻ o, F (x.1, (x.2, o)) ∂(counted loss see).see (x.1, u.1 x.2) = F (x.1, (x.2, see (x.1, u.1 x.2))) := fun x => by
    have m0 : Measurable fun o => F (x.1, (x.2, o)) := hF.comp (by fun_prop)
    change ∫⁻ o, _ ∂(Kernel.deterministic see Measurable.of_discrete (x.1, u.1 x.2)) = _
    rw [Kernel.deterministic_apply, lintegral_dirac' _ m0]
  have m1 : Measurable fun x : W × S => F (x.1, (x.2, see (x.1, u.1 x.2))) := hF.comp (measurable_fst.prodMk (measurable_snd.prodMk (hs.comp (way_meas u))))
  rw [lint_told _ _ hF]
  simp only [e]
  rw [held, held, lintegral_map m1 (held_meas f), lintegral_map hF (held_meas _)]

lemma held_left (f : W → S) (g : Rule S S') : left (held f) g = held fun w => g.1 (f w) := by
  rw [left, held, Measure.map_map (left_meas g) (held_meas f)]; rfl

lemma held_lacks (f : W → S) (u : Rule S U) : lacks (counted loss see) (held f) u = (Fintype.card W : ℝ≥0∞)⁻¹ * ((∑ w, loss (w, u.1 (f w)) : ℕ) : ℝ≥0∞) := by
  have m1 : Measurable fun x : W × S => (counted loss see).lack (x.1, u.1 x.2) := (counted loss see).meas.comp (way_meas u)
  rw [lacks, held, lintegral_map m1 (held_meas f), lint_even]
  push_cast; rfl

/-- What the state is, in an agent's life. -/
def nowIs (see : W × U → O) (f₀ : W → S) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) : ℕ → W → S
  | 0 => f₀
  | m + 1 => fun w => (wr m).1 (nowIs see f₀ act wr m w, see (w, (act m).1 (nowIs see f₀ act wr m w)))

lemma held_lived (f₀ : W → S) (act : ℕ → Rule S U) (wr : ℕ → Rule (S × O) S) (m : ℕ) : lived (counted loss see) (held f₀) act wr m = held (nowIs see f₀ act wr m) := by
  induction m with
  | zero => rfl
  | succ m ih => rw [lived, ih, held_told, held_left]; rfl

/-- One dear episode and then none that loses. -/
lemma one_dear {f₀ : W → S} {act : ℕ → Rule S U} {wr : ℕ → Rule (S × O) S} (h : ∀ m w, loss (w, (act (m + 1)).1 (nowIs see f₀ act wr (m + 1) w)) = 0) {K : ℕ} (h0 : ∀ w, loss (w, (act 0).1 (f₀ w)) = K) (N : ℕ) : loses (counted loss see) (held f₀) act wr N ≤ K := by
  have up : loses (counted loss see) (held f₀) act wr N ≤ loses (counted loss see) (held f₀) act wr (N + 1) := sum_le_sum_of_subset (range_mono (by omega))
  refine up.trans (le_of_eq ?_)
  rw [loses, sum_range_succ', sum_eq_zero fun m _ => by rw [held_lived, held_lacks, sum_eq_zero fun w _ => h m w]; simp, zero_add]
  rw [lived, held_lacks]
  simp only [h0, sum_const, card_univ, smul_eq_mul]
  rw [Nat.cast_mul, ← mul_assoc, ENNReal.inv_mul_cancel (by simp [Fintype.card_ne_zero]) (ENNReal.natCast_ne_top _), one_mul]
end Counted

lemma eighth {a b : ℕ} (h : 8 * a ≤ b) : (a : ℝ≥0∞) ≤ ((Fintype.card (Bool × Bool × Bool) : ℕ) : ℝ≥0∞)⁻¹ * (b : ℝ≥0∞) := by
  have e : ((Fintype.card (Bool × Bool × Bool) : ℕ) : ℝ≥0∞) = 8 := by simp
  rw [e]
  calc (a : ℝ≥0∞) = 8⁻¹ * (8 * a) := by rw [← mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul]
    _ ≤ _ := by gcongr; exact_mod_cast h


/-! ### The whole record's critic can lead a small state astray -/

section Astray

/-- The world is three bits. Four ways guess the first two (`0` to `3`), two guess the third (`4`, `5`): a wrong guess loses one. Way `6` looks at the first two and loses one, way `7` asks for the third and loses twenty. -/
def dearLoss (x : (Bool × Bool × Bool) × Fin 8) : ℕ :=
  match x.2 with
  | 0 => if x.1.1 = false ∧ x.1.2.1 = false then 0 else 1
  | 1 => if x.1.1 = false ∧ x.1.2.1 = true then 0 else 1
  | 2 => if x.1.1 = true ∧ x.1.2.1 = false then 0 else 1
  | 3 => if x.1.1 = true ∧ x.1.2.1 = true then 0 else 1
  | 4 => if x.1.2.2 = false then 0 else 1
  | 5 => if x.1.2.2 = true then 0 else 1
  | 6 => 1
  | 7 => 20
def dearSee (x : (Bool × Bool × Bool) × Fin 8) : Bool × Bool :=
  if x.2 = 6 then (x.1.1, x.1.2.1) else if x.2 = 7 then (x.1.2.2, false) else (false, false)
noncomputable def dear : Body (Bool × Bool × Bool) (Fin 8) (Bool × Bool) := counted dearLoss dearSee

lemma blank_held {S : Type} [MeasurableSpace S] (s : S) : blank (even (Bool × Bool × Bool)) s = held fun _ => s := rfl
instance {S : Type} [MeasurableSpace S] (s : S) : IsProbabilityMeasure (blank (even (Bool × Bool × Bool)) s) := by rw [blank_held]; infer_instance

/-- With the whole record one look is enough for ever. -/
lemma dear_full (n : ℕ) (s : Bool) : full dear n (blank (even (Bool × Bool × Bool)) s) ≤ 1 := by
  let c : Rule Bool (Bool × Bool) := ⟨fun _ => (false, false), measurable_const⟩
  let act : ℕ → Rule (Bool × Bool) (Fin 8) := fun m => ⟨fun s => if m = 0 then 6 else if s = (false, false) then 0 else if s = (false, true) then 1 else if s = (true, false) then 2 else 3, Measurable.of_discrete⟩
  let wr : ℕ → Rule ((Bool × Bool) × (Bool × Bool)) (Bool × Bool) := fun m => ⟨fun x => if m = 0 then x.2 else x.1, Measurable.of_discrete⟩
  have h1 : left (blank (even (Bool × Bool × Bool)) s) c = held fun _ => ((false, false) : Bool × Bool) := by rw [blank_held, held_left]
  have now : ∀ m, nowIs dearSee (fun _ => (false, false)) act wr (m + 1) = fun w => (w.1, w.2.1) := fun m => by
    induction m with
    | zero => funext w; simp [nowIs, act, wr, dearSee]
    | succ m ih => funext w; rw [nowIs, ih]; simp [wr]
  refine (full_left n _ c).trans (h1 ▸ (full_loses _ act wr n).trans ?_)
  have none : ∀ w : Bool × Bool × Bool, dearLoss (w, if (w.1, w.2.1) = (false, false) then 0 else if (w.1, w.2.1) = (false, true) then 1 else if (w.1, w.2.1) = (true, false) then 2 else 3) = 0 := by decide +kernel
  have free : ∀ m w, dearLoss (w, (act (m + 1)).1 (nowIs dearSee (fun _ => (false, false)) act wr (m + 1) w)) = 0 := fun m w => by
    rw [now]; exact none w
  have first : ∀ w : Bool × Bool × Bool, dearLoss (w, (act 0).1 (false, false)) = 1 := fun w => rfl
  have := one_dear free first n
  rw [Nat.cast_one] at this
  exact this

def look : Rule Bool (Fin 8) := ⟨fun _ => 6, measurable_const⟩

/-- To ask for the third bit in a state that says nothing of it loses five at the least. -/
lemma asks_dear (f : Bool × Bool × Bool → Bool) (hf : ∀ a b, f (a, b, false) = f (a, b, true)) (u : Rule Bool (Fin 8)) (w) (hw : u.1 (f w) = 7) : 5 ≤ lacks dear (held f) u := by
  have e : lacks dear (held f) u = _ := held_lacks (loss := dearLoss) (see := dearSee) f u
  rw [e, show (5 : ℝ≥0∞) = ((5 : ℕ) : ℝ≥0∞) by norm_num]
  refine eighth ?_
  obtain ⟨a, b, c⟩ := w
  have w1 : u.1 (f (a, b, false)) = 7 := by cases c; exacts [hw, (hf a b) ▸ hw]
  have w2 : u.1 (f (a, b, true)) = 7 := (hf a b) ▸ w1
  have ne : ((a, b, false) : Bool × Bool × Bool) ≠ (a, b, true) := by simp
  calc 8 * 5 = ∑ w ∈ {((a, b, false) : Bool × Bool × Bool), (a, b, true)}, dearLoss (w, u.1 (f w)) := by rw [sum_pair ne, w1, w2]; simp [dearLoss]
    _ ≤ _ := sum_le_sum_of_subset (subset_univ _)

/-- By the whole record's critic a look is never dearer than four. -/
lemma looks_cheap (f : Bool × Bool × Bool → Bool) (m : ℕ) : lacks dear (held f) look + critic dear (m + 1) (left (told dear (held f) look) keep) ≤ 4 := by
  have l2 : lacks dear (held f) look ≤ 1 := by
    have e : lacks dear (held f) look = _ := held_lacks (loss := dearLoss) (see := dearSee) f look
    rw [e]; simp only [look, dearLoss, sum_const, card_univ, smul_eq_mul, mul_one]
    rw [ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _)]
  have l3 : critic dear (m + 1) (left (told dear (held f) look) keep) ≤ 3 * 1 :=
    (critic_blank (s₀ := false) ((told_fst (held f) look keep).trans (held_fst f)) (Nat.lt_succ_self (m + 1))).trans (mul_le_mul_right (dear_full _ _) _)
  exact (add_le_add l2 l3).trans (by norm_num)

/-- **Going by the whole record's critic may be bad beside others on the SAME states.** With one bit, whoever goes by it loses three eighths in every episode for ever: it never asks for the third bit, since the whole record would do with one look at the first two, which one bit can't hold. On the same bit another loses 20 in all. So the sum of `gives`, taken along the first one's life, grows with `N`, and is no price of the memory. -/
theorem astray {z : ℕ → ℝ≥0∞} (hz : ∀ m, z m < 1) {act : ℕ → Rule Bool (Fin 8)} {wr : ℕ → Rule (Bool × (Bool × Bool)) Bool} (h : Goes dear Set.univ (fun m ν _ => critic dear m ν) z (blank (even (Bool × Bool × Bool)) false) act wr) (N : ℕ) :
    N * (8⁻¹ * 3 : ℝ≥0∞) ≤ loses dear (blank (even (Bool × Bool × Bool)) false) act wr N ∧
    ∃ act' wr', loses dear (blank (even (Bool × Bool × Bool)) false) act' wr' N ≤ 20 := by
  constructor
  · have lv : ∀ m, lived dear (blank (even (Bool × Bool × Bool)) false) act wr m = held (nowIs dearSee (fun _ => false) act wr m) := held_lived (loss := dearLoss) (see := dearSee) _ act wr
    have step : ∀ m, (∀ a b, nowIs dearSee (fun _ => false) act wr m (a, b, false) = nowIs dearSee (fun _ => false) act wr m (a, b, true)) → ∀ w, (act m).1 (nowIs dearSee (fun _ => false) act wr m w) ≠ 7 := fun m hm w hw => by
      have l := asks_dear _ hm (act m) w hw
      have k := (h m).2 look keep (Set.mem_univ _)
      simp only [lv m] at k
      have c := looks_cheap (nowIs dearSee (fun _ => false) act wr m) m
      have k1 := l.trans (le_self_add.trans k)
      have k2 := k1.trans (add_le_add c le_rfl)
      have k3 : (4 : ℝ≥0∞) + z m < 4 + 1 := ENNReal.add_lt_add_left (by norm_num) (hz m)
      have k4 : (4 : ℝ≥0∞) + 1 = 5 := by norm_num
      exact lt_irrefl _ ((k2.trans_lt k3).trans_eq k4)
    have blind : ∀ m, ∀ a b, nowIs dearSee (fun _ => false) act wr m (a, b, false) = nowIs dearSee (fun _ => false) act wr m (a, b, true) := fun m => by
      induction m with
      | zero => exact fun _ _ => rfl
      | succ m ih =>
        intro a b
        have n7 := step m ih (a, b, true)
        rw [nowIs]
        simp only [ih a b]
        simp only [dearSee, n7, ite_false]
    rw [loses, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
    refine sum_le_sum fun m _ => ?_
    rw [lv m]
    have e : lacks dear (held (nowIs dearSee (fun _ => false) act wr m)) (act m) = _ := held_lacks (loss := dearLoss) (see := dearSee) _ (act m)
    rw [e, show ((Fintype.card (Bool × Bool × Bool) : ℕ) : ℝ≥0∞) = 8 by simp]
    refine mul_le_mul_right ?_ _
    have key : ∀ (p q r s : Bool) (x y : Fin 8), 3 ≤ ∑ w : Bool × Bool × Bool, dearLoss (w, if (if w.1 then (if w.2.1 then p else q) else (if w.2.1 then r else s)) then x else y) := by decide +kernel
    set f := nowIs dearSee (fun _ => false) act wr m
    have ff : ∀ w : Bool × Bool × Bool, (act m).1 (f w) = if (if w.1 then (if w.2.1 then f (true, true, true) else f (true, false, true)) else (if w.2.1 then f (false, true, true) else f (false, false, true))) then (act m).1 true else (act m).1 false := by
      have g : ∀ b : Bool, (act m).1 b = if b then (act m).1 true else (act m).1 false := by intro b; cases b <;> rfl
      rintro ⟨a, b, c⟩
      rw [g (f (a, b, c))]
      have : f (a, b, c) = f (a, b, true) := by cases c; exacts [blind m a b, rfl]
      rw [this]; cases a <;> cases b <;> rfl
    simp only [ff]
    exact_mod_cast key _ _ _ _ _ _
  · let act' : ℕ → Rule Bool (Fin 8) := fun m => ⟨fun s => if m = 0 then 7 else if s then 5 else 4, Measurable.of_discrete⟩
    let wr' : ℕ → Rule (Bool × (Bool × Bool)) Bool := fun m => ⟨fun x => if m = 0 then x.2.1 else x.1, Measurable.of_discrete⟩
    have now : ∀ m, nowIs dearSee (fun _ => false) act' wr' (m + 1) = fun w => w.2.2 := fun m => by
      induction m with
      | zero => funext w; simp [nowIs, act', wr', dearSee]
      | succ m ih => funext w; rw [nowIs, ih]; simp [wr']
    refine ⟨act', wr', ?_⟩
    have none : ∀ w : Bool × Bool × Bool, dearLoss (w, if w.2.2 = true then 5 else 4) = 0 := by decide +kernel
    have free : ∀ m w, dearLoss (w, (act' (m + 1)).1 (nowIs dearSee (fun _ => false) act' wr' (m + 1) w)) = 0 := fun m w => by
      rw [now]; exact none w
    have first : ∀ w : Bool × Bool × Bool, dearLoss (w, (act' 0).1 false) = 20 := fun w => rfl
    have := one_dear free first N
    exact_mod_cast this
end Astray


/-! ### Without a blank start it is false -/

section Knows

/-- The world is three bits `a, b, y`. Two ways guess whether `a` and `b` differ (`0`, `1`): a wrong guess loses sixteen. Two guess `y` (`2`, `3`): right loses six, wrong ten. All four show `y`. Way `4` asks for `b` and loses 96. Nothing shows `a`. -/
def forkLoss (x : (Bool × Bool × Bool) × Fin 5) : ℕ :=
  match x.2 with
  | 0 => if xor x.1.1 x.1.2.1 = false then 0 else 16
  | 1 => if xor x.1.1 x.1.2.1 = true then 0 else 16
  | 2 => if x.1.2.2 = false then 6 else 10
  | 3 => if x.1.2.2 = true then 6 else 10
  | 4 => 96
def forkSee (x : (Bool × Bool × Bool) × Fin 5) : Bool := if x.2 = 4 then x.1.2.1 else x.1.2.2
noncomputable def fork : Body (Bool × Bool × Bool) (Fin 5) Bool := counted forkLoss forkSee

/-- A state that is a table of two bits. -/
def tab (p q r s a y : Bool) : Bool := if a then (if y then p else q) else (if y then r else s)

lemma fork_lacks (f : Bool × Bool × Bool → Bool) (u : Rule Bool (Fin 5)) {n : ℕ} (h : 8 * n ≤ ∑ w, forkLoss (w, u.1 (f w))) : (n : ℝ≥0∞) ≤ lacks fork (held f) u := by
  have e : lacks fork (held f) u = _ := held_lacks (loss := forkLoss) (see := forkSee) f u
  rw [e]; exact eighth h

lemma two (u : Rule Bool (Fin 5)) : ∃ i j, ∀ b, u.1 b = if b then i else j := ⟨u.1 true, u.1 false, fun b => by cases b <;> rfl⟩
lemma of_eight (n : ℕ) : (8 : ℝ≥0∞)⁻¹ * ((8 * n : ℕ) : ℝ≥0∞) = n := by push_cast; rw [← mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul]

lemma of_ay {f : Bool × Bool × Bool → Bool} (hf : ∀ a y, f (a, false, y) = f (a, true, y)) : f = fun w => tab (f (true, true, true)) (f (true, true, false)) (f (false, true, true)) (f (false, true, false)) w.1 w.2.2 := by
  funext ⟨a, b, y⟩
  have : f (a, b, y) = f (a, true, y) := by cases b; exacts [hf a y, rfl]
  rw [this]; cases a <;> cases y <;> rfl
lemma of_by {f : Bool × Bool × Bool → Bool} (hf : ∀ b y, f (false, b, y) = f (true, b, y)) : f = fun w => tab (f (true, true, true)) (f (true, true, false)) (f (true, false, true)) (f (true, false, false)) w.2.1 w.2.2 := by
  funext ⟨a, b, y⟩
  have : f (a, b, y) = f (true, b, y) := by cases a; exacts [hf b y, rfl]
  rw [this]; cases b <;> cases y <;> rfl

lemma ay_six {f : Bool × Bool × Bool → Bool} (hf : ∀ a y, f (a, false, y) = f (a, true, y)) (u : Rule Bool (Fin 5)) : 6 ≤ lacks fork (held f) u := by
  have key : ∀ (p q r s : Bool) (i j : Fin 5), 8 * 6 ≤ ∑ w : Bool × Bool × Bool, forkLoss (w, if tab p q r s w.1 w.2.2 then i else j) := by decide +kernel
  rw [show (6 : ℝ≥0∞) = ((6 : ℕ) : ℝ≥0∞) by norm_num]
  obtain ⟨i, j, t⟩ := two u
  refine fork_lacks f u ?_
  rw [of_ay hf]; simp only [t]; exact key _ _ _ _ _ _

lemma by_six {f : Bool × Bool × Bool → Bool} (hf : ∀ b y, f (false, b, y) = f (true, b, y)) (u : Rule Bool (Fin 5)) : 6 ≤ lacks fork (held f) u := by
  have key : ∀ (p q r s : Bool) (i j : Fin 5), 8 * 6 ≤ ∑ w : Bool × Bool × Bool, forkLoss (w, if tab p q r s w.2.1 w.2.2 then i else j) := by decide +kernel
  rw [show (6 : ℝ≥0∞) = ((6 : ℕ) : ℝ≥0∞) by norm_num]
  obtain ⟨i, j, t⟩ := two u
  refine fork_lacks f u ?_
  rw [of_by hf]; simp only [t]; exact key _ _ _ _ _ _

/-- To ask in any state such an agent may be in loses 24 at the least. -/
lemma ay_asks {f : Bool × Bool × Bool → Bool} (hf : ∀ a y, f (a, false, y) = f (a, true, y)) (u : Rule Bool (Fin 5)) (w) (hw : u.1 (f w) = 4) : 24 ≤ lacks fork (held f) u := by
  have key : ∀ (p q r s : Bool) (i j : Fin 5), (∃ w : Bool × Bool × Bool, (if tab p q r s w.1 w.2.2 then i else j) = 4) → 8 * 24 ≤ ∑ w : Bool × Bool × Bool, forkLoss (w, if tab p q r s w.1 w.2.2 then i else j) := by decide +kernel
  rw [show (24 : ℝ≥0∞) = ((24 : ℕ) : ℝ≥0∞) by norm_num]
  obtain ⟨i, j, t⟩ := two u
  refine fork_lacks f u ?_
  rw [of_ay hf] at hw ⊢; simp only [t] at hw ⊢; exact key _ _ _ _ _ _ ⟨w, hw⟩

/-- A state that isn't just `y` loses seven at the least. -/
lemma ay_seven {f : Bool × Bool × Bool → Bool} (hf : ∀ a y, f (a, false, y) = f (a, true, y)) (hn : ¬ ∀ b y, f (false, b, y) = f (true, b, y)) (u : Rule Bool (Fin 5)) : 7 ≤ lacks fork (held f) u := by
  have key : ∀ (p q r s : Bool) (i j : Fin 5), ¬ (p = r ∧ q = s) → 8 * 7 ≤ ∑ w : Bool × Bool × Bool, forkLoss (w, if tab p q r s w.1 w.2.2 then i else j) := by decide +kernel
  rw [show (7 : ℝ≥0∞) = ((7 : ℕ) : ℝ≥0∞) by norm_num]
  obtain ⟨i, j, t⟩ := two u
  refine fork_lacks f u ?_
  rw [of_ay hf] at hn ⊢; simp only [t]
  refine key _ _ _ _ _ _ fun ⟨h1, h2⟩ => hn fun b y => ?_
  simp only [h1, h2]; cases y <;> rfl

lemma start_eight (u : Rule Bool (Fin 5)) : 8 ≤ lacks fork (held fun w : Bool × Bool × Bool => w.1) u := by
  have key : ∀ (i j : Fin 5), 8 * 8 ≤ ∑ w : Bool × Bool × Bool, forkLoss (w, if w.1 then i else j) := by decide +kernel
  rw [show (8 : ℝ≥0∞) = ((8 : ℕ) : ℝ≥0∞) by norm_num]
  obtain ⟨i, j, t⟩ := two u
  refine fork_lacks _ u ?_
  simp only [t]; exact key _ _

/-- What a state is after an episode. -/
def after (f : Bool × Bool × Bool → Bool) (u : Rule Bool (Fin 5)) (g : Rule (Bool × Bool) Bool) : Bool × Bool × Bool → Bool := fun w => g.1 (f w, forkSee (w, u.1 (f w)))
lemma fork_next (f : Bool × Bool × Bool → Bool) (u : Rule Bool (Fin 5)) (g : Rule (Bool × Bool) Bool) : left (told fork (held f) u) g = held (after f u g) := by
  have e : told fork (held f) u = _ := held_told (loss := forkLoss) (see := forkSee) f u
  rw [e, held_left]; rfl

lemma after_ay {f : Bool × Bool × Bool → Bool} (hf : ∀ a y, f (a, false, y) = f (a, true, y)) {u : Rule Bool (Fin 5)} (g : Rule (Bool × Bool) Bool) (hu : ∀ w, u.1 (f w) ≠ 4) (a y) : after f u g (a, false, y) = after f u g (a, true, y) := by
  simp only [after, forkSee, hu, ite_false, hf a y]
lemma after_by {f : Bool × Bool × Bool → Bool} (hf : ∀ b y, f (false, b, y) = f (true, b, y)) (u : Rule Bool (Fin 5)) (g : Rule (Bool × Bool) Bool) (b y) : after f u g (false, b, y) = after f u g (true, b, y) := by
  simp only [after, forkSee, hf b y]

variable {C : Says (Bool × Bool × Bool) Bool}

/-- With two episodes to go, a state that isn't just `y` is told at thirteen at the least … -/
lemma thirteen (hC : Solves fork Set.univ C) {f : Bool × Bool × Bool → Bool} (hf : ∀ a y, f (a, false, y) = f (a, true, y)) (hn : ¬ ∀ b y, f (false, b, y) = f (true, b, y)) : 13 ≤ C 1 (held f) := by
  have h1 := Play.best_le (states_stays (B := fork) (G := Set.univ) (S := Bool) (Set.mem_univ _)) (solves_play ⟨keep, Set.mem_univ _⟩ hC) 2 1 ⟨held f, inferInstance⟩ le_rfl
  refine le_trans (le_iInf fun x => ?_) h1
  have e : (states fork Set.univ).next ⟨held f, inferInstance⟩ x = ⟨held (after f x.1 x.2.1), inferInstance⟩ := Subtype.ext (fork_next f x.1 x.2.1)
  rw [e]
  by_cases hu : ∃ w, x.1.1 (f w) = 4
  · obtain ⟨w, hw⟩ := hu
    exact le_trans (by norm_num) ((ay_asks hf x.1 w hw).trans le_self_add)
  · push Not at hu
    refine le_trans (by norm_num : (13 : ℝ≥0∞) ≤ 7 + 6) (add_le_add (ay_seven hf hn x.1) (le_iInf fun y => (ay_six (after_ay hf x.2.1 hu) y.1).trans le_self_add))

/-- … and one that is `y` at twelve at the most. -/
lemma twelve (hC : Solves fork Set.univ C) : C 1 (held fun w : Bool × Bool × Bool => w.2.2) ≤ 12 := by
  rw [hC]
  refine (min_le_left _ _).trans ?_
  let u : Rule Bool (Fin 5) := ⟨fun s => if s then 3 else 2, Measurable.of_discrete⟩
  have k : ∑ w : Bool × Bool × Bool, forkLoss (w, if w.2.2 then 3 else 2) = 8 * 6 := by decide +kernel
  have c : cert fork (held fun w : Bool × Bool × Bool => w.2.2) ≤ 6 := (iInf_le _ u).trans (by
    have e : lacks fork (held fun w : Bool × Bool × Bool => w.2.2) u = _ := held_lacks (loss := forkLoss) (see := forkSee) _ u
    rw [e]; simp only [u]; rw [k, show ((Fintype.card (Bool × Bool × Bool) : ℕ) : ℝ≥0∞) = 8 by simp]
    rw [of_eight]; norm_num)
  calc _ ≤ ((1 + 1 : ℕ) : ℝ≥0∞) * 6 := mul_le_mul_right c _
    _ = 12 := by norm_num

/-- **Where the state knows something at the start, `near_states` and `enough` are false without a blank start.** The one bit holds `a`, which nothing will show again. EVERY agent that goes by ANY solution of the equation writes over it in its first episode, for a small gain that is worth it for a life of two; then it loses six in each for ever. On the same bit, from the same start, another loses 96 in all. -/
theorem knows (hC : Solves fork Set.univ C) {z : ℕ → ℝ≥0∞} (hz : z 0 < 1) {act : ℕ → Rule Bool (Fin 5)} {wr : ℕ → Rule (Bool × Bool) Bool} (h : Goes fork Set.univ C z (held fun w : Bool × Bool × Bool => w.1) act wr) (N : ℕ) :
    N * 6 ≤ loses fork (held fun w : Bool × Bool × Bool => w.1) act wr N ∧
    ∃ act' wr', loses fork (held fun w : Bool × Bool × Bool => w.1) act' wr' N ≤ 96 := by
  constructor
  · let f₀ : Bool × Bool × Bool → Bool := fun w => w.1
    have f0 : ∀ a y, f₀ (a, false, y) = f₀ (a, true, y) := fun _ _ => rfl
    let u : Rule Bool (Fin 5) := ⟨fun _ => 0, measurable_const⟩
    let g : Rule (Bool × Bool) Bool := ⟨Prod.snd, measurable_snd⟩
    have hy : after f₀ u g = fun w => w.2.2 := by funext w; simp [after, u, g, forkSee]
    have l0 : lacks fork (held f₀) u ≤ 8 := by
      have k : ∑ w : Bool × Bool × Bool, forkLoss (w, 0) = 8 * 8 := by decide +kernel
      have e : lacks fork (held f₀) u = _ := held_lacks (loss := forkLoss) (see := forkSee) _ u
      rw [e]; simp only [u]; rw [k, show ((Fintype.card (Bool × Bool × Bool) : ℕ) : ℝ≥0∞) = 8 by simp]
      rw [of_eight]; norm_num
    have k := (h 0).2 u g (Set.mem_univ _)
    have v1 : lived fork (held f₀) act wr 1 = held (after f₀ (act 0) (wr 0)) := fork_next f₀ (act 0) (wr 0)
    change lacks fork (held f₀) (act 0) + C 1 (lived fork (held f₀) act wr 1) ≤ lacks fork (held f₀) u + C 1 (left (told fork (held f₀) u) g) + z 0 at k
    simp only [v1, fork_next, hy] at k
    have k1 : lacks fork (held f₀) (act 0) + C 1 (held (after f₀ (act 0) (wr 0))) < 21 := calc
      _ ≤ 8 + 12 + z 0 := k.trans (add_le_add (add_le_add l0 (twelve hC)) le_rfl)
      _ < 8 + 12 + 1 := ENNReal.add_lt_add_left (by norm_num) hz
      _ = 21 := by norm_num
    have na : ∀ w, (act 0).1 (f₀ w) ≠ 4 := fun w hw => by
      have := ((ay_asks f0 (act 0) w hw).trans le_self_add).trans_lt k1
      norm_num at this
    have gone : ∀ b y, after f₀ (act 0) (wr 0) (false, b, y) = after f₀ (act 0) (wr 0) (true, b, y) := by
      by_contra hn
      have := (add_le_add (start_eight (act 0)) (thirteen hC (after_ay f0 (wr 0) na) hn)).trans_lt k1
      norm_num at this
    have all : ∀ m, ∃ f, lived fork (held f₀) act wr (m + 1) = held f ∧ ∀ b y, f (false, b, y) = f (true, b, y) := fun m => by
      induction m with
      | zero => exact ⟨_, v1, gone⟩
      | succ m ih =>
        obtain ⟨f, e, hf⟩ := ih
        exact ⟨after f (act (m + 1)) (wr (m + 1)), by rw [lived, e, fork_next], after_by hf _ _⟩
    rw [loses, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
    refine sum_le_sum fun m _ => ?_
    cases m with
    | zero => exact ay_six f0 (act 0)
    | succ m =>
      obtain ⟨f, e, hf⟩ := all m
      change 6 ≤ lacks fork (lived fork (held f₀) act wr (m + 1)) (act (m + 1))
      rw [e]; exact by_six hf _
  · let act' : ℕ → Rule Bool (Fin 5) := fun m => ⟨fun s => if m = 0 then 4 else if s then 1 else 0, Measurable.of_discrete⟩
    let wr' : ℕ → Rule (Bool × Bool) Bool := fun m => ⟨fun x => if m = 0 then xor x.1 x.2 else x.1, Measurable.of_discrete⟩
    have now : ∀ m, nowIs forkSee (fun w => w.1) act' wr' (m + 1) = fun w => xor w.1 w.2.1 := fun m => by
      induction m with
      | zero => funext w; simp [nowIs, act', wr', forkSee]
      | succ m ih => funext w; rw [nowIs, ih]; simp [wr']
    refine ⟨act', wr', ?_⟩
    have none : ∀ w : Bool × Bool × Bool, forkLoss (w, if xor w.1 w.2.1 = true then 1 else 0) = 0 := by decide +kernel
    have free : ∀ m w, forkLoss (w, (act' (m + 1)).1 (nowIs forkSee (fun w => w.1) act' wr' (m + 1) w)) = 0 := fun m w => by
      rw [now]; exact none w
    have first : ∀ w : Bool × Bool × Bool, forkLoss (w, (act' 0).1 w.1) = 96 := fun w => rfl
    have := one_dear free first N
    exact_mod_cast this
end Knows


end Checks
end OneEquation
end Bamdp

#print axioms Bamdp.OneEquation.Checks.a_program
#print axioms Bamdp.OneEquation.Checks.restart
#print axioms Bamdp.OneEquation.Checks.any_start
#print axioms Bamdp.OneEquation.Checks.enough_on_life
#print axioms Bamdp.OneEquation.Checks.holds_all
#print axioms Bamdp.OneEquation.Checks.both_once
#print axioms Bamdp.OneEquation.Checks.astray
#print axioms Bamdp.OneEquation.Checks.knows

