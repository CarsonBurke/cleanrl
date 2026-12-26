import BamdpPracticeLinked

/-!
# Choosing among agents: with wrong forecasts, and with none

A library holds agents for the whole life. Rollout follows, in every episode, the agent with the least forecast of the loss up to episode `N`. `BamdpPracticeLinked.rollout`: with exact forecasts it loses at most what
the best agent of the library loses. Here: what wrong forecasts cost, what rollout cannot do, and rules that need no forecast.

**Wrong forecasts** (any `Process`, any prior).
* `rough_rollout`: errors are charged once at the start, and then only where the rule changes agent, in the mean over the rule's own path: how much the forecast of the new agent is too low and that of the old
  one too high. The margin by which the new forecast was lower is taken off. Errors at any other history, or of agents that are not taken, are free. It also holds from any later history.
* `margin_rollout`: errors up to `e`, and a change only if the new forecast is lower by `2 e`: `2 e` in all, however long the life. `ratio_rollout`: forecasts right up to a factor `ρ`, and a change only if the new
  one is lower by `ρ ^ 2`: factor `ρ ^ 2`.
* `no_margin`: without a margin `2 e N`. `every_episode`: this is attained, up to as little as one likes, beside an agent that loses nothing.
* `start_charge`: `2 e` at the start cannot be avoided by any use of the forecasts.
* An agent that is chosen at the start and never left has the bound `2 e` too. What a margin buys is that later and better forecasts can be used without risk.

**What rollout does not do.** `fallback_fails`: the library holds plans that try one thing and then fall back on a safe skill. Rollout with exact values loses `c`, any `c < 2 N / 3`, where trying in turn
loses 1. A rule that puts short plans together, as the campaign rule does, is therefore not covered by rollout over the same short plans. It is covered once the rule itself is an agent of the library.

**No forecast** (`Shares`). A member of the library works in runs, each with a loss of at most a budget `b i`. The rule never leaves a run. Between runs it takes the member for which (loss so far + `b i`) / `w i` is
least. The shares `w` are fixed and add up to at most 1.
* `shares`, `against_member`: in every world, the loss is at most (loss of member `i` alone + `b i`) / `w i`, for every `i`.
* `skill_budget`: members are (skill, budget `2 ^ j b`), each run from the first weights. With equal shares: `K (J + 1)` times (the best member's loss + its budget). `J` is at most about `log N`.
* `least_lost`, `least_lost_mean`: if every skill has its own saved weights, budgets are not needed. Practise a skill that has lost least so far: at most `K` (loss of any agent `+ b`), in every world, so also
  against the Bayes optimum for any prior, and against agents that go to and fro between skills. Practice may do harm. No `log N`.
* `signals`: a skill shows a signal before it pays. Spend the same on the skills that have shown it and on those that have not, and in each pile the same on each skill: `2 K (m + b) + 2 F (loss of any agent + b) + 3 b`, if the
  skills that the other agent uses show the signal within a loss `m`, and `F` skills would show it within `N` practices. False signals only raise `F`. The rule knows neither `m` nor `F`. `signals_safe`: if signals are missing or mean
  nothing, `2 (K + F) (loss + b) + 3 b`.
* `signals_needed`: every rule loses at least `min N ((K - F) m + F M)` in some world where one skill alone loses `M`. With `F = K`: `K M`, the factor `K` for rules that see only what was practised.

What it does not say.
* Loss counts from 0, so the best pay has to be known. If every skill keeps losing `s` per episode, so does the loss of the other agent, and a factor on it says little (`Hidden.floor_log`).
* `skill_budget` compares with its members, not with the Bayes optimum. If only the first weights can be put back and skills help each other, the good plan may be an order of skills that no member has.
* `least_lost` and `signals` need one set of weights per skill. What one skill could learn from another is lost to the rule and to the agents compared with.
* `margin_rollout` and `ratio_rollout` need the size of the error, and are about whole-life agents, not about campaigns.
* `signals_needed` is for rules without lots.

No claim that anything here is new. Following the best of several policies afresh in every state: policy switching and parallel rollout, Chang, Givan and Chong 2004. For a policy that is greedy to a wrong value function,
errors weighted by the visits of its own path, and a factor 2 that is sharp: Hansson and Wahlberg, arXiv 2605.22965. For runs with random length and unknown law, shares over budgets `2 ^ j` cost a factor `log`, and no
strategy avoids it: Luby, Sinclair and Zuckerman 1993, Theorems 5 and 7.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice

/-! ### Rollout with wrong forecasts -/

namespace Process
variable {Θ I O : Type*} [MeasurableSpace Θ] {X : Process Θ I O} {μ : Measure Θ} [Countable O] [IsFiniteMeasure μ]

/-- `P H` is the agent followed after `H`. The rule plays `fun H => P H H`. This is the mean, over its own `n` next outcomes but the last, of the sum of `c` at the histories at which it changes agent. -/
noncomputable def switches (X : Process Θ I O) (μ : Measure Θ) (P : List (I × O) → List (I × O) → I) (c : List (I × O) → ℝ≥0∞) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | 1, _ => 0
  | n + 2, H => ∑' o, ((if P ((P H H, o) :: H) = P H then 0 else c ((P H H, o) :: H) * X.mass μ ((P H H, o) :: H)) + switches X μ P c (n + 1) ((P H H, o) :: H))

/-- The rule keeps its agent, or takes one whose forecast is lower by the margin. `F H σ` is the forecast of the loss of `σ` from `H` to episode `N`. -/
def Keeps (N : ℕ) (P : List (I × O) → List (I × O) → I) (F : List (I × O) → (List (I × O) → I) → ℝ≥0∞) (margin : List (I × O) → ℝ≥0∞) : Prop :=
  ∀ s G, (s :: G).length < N → P (s :: G) = P G ∨ F (s :: G) (P (s :: G)) + margin (s :: G) ≤ F (s :: G) (P G)

/-- `F H σ` is at most `lo H σ` below the expected loss of `σ` from `H` to episode `N`, and at most `hi H σ` above. -/
structure Within (X : Process Θ I O) (μ : Measure Θ) (N : ℕ) (F lo hi : List (I × O) → (List (I × O) → I) → ℝ≥0∞) (H : List (I × O)) (σ σ' : List (I × O) → I) : Prop where
  below : X.play μ σ (N - H.length) H ≤ (F H σ + lo H σ) * X.mass μ H
  above : F H σ' * X.mass μ H ≤ X.play μ σ' (N - H.length) H + hi H σ' * X.mass μ H

variable {N : ℕ} {P : List (I × O) → List (I × O) → I} {F lo hi : List (I × O) → (List (I × O) → I) → ℝ≥0∞} {margin : List (I × O) → ℝ≥0∞}

omit [Countable O] [IsFiniteMeasure μ] in
lemma step_down {H : List (I × O)} {σ σ' : List (I × O) → I} (h : X.Within μ N F lo hi H σ σ') {m m' : ℝ≥0∞} (hF : F H σ + m ≤ F H σ' + m') :
    X.play μ σ (N - H.length) H + m * X.mass μ H ≤ X.play μ σ' (N - H.length) H + (m' + (lo H σ + hi H σ')) * X.mass μ H := by
  calc _ ≤ (F H σ + lo H σ) * X.mass μ H + m * X.mass μ H := add_le_add h.below le_rfl
    _ = (F H σ + m) * X.mass μ H + lo H σ * X.mass μ H := by ring
    _ ≤ (F H σ' + m') * X.mass μ H + lo H σ * X.mass μ H := by gcongr
    _ = F H σ' * X.mass μ H + (m' + lo H σ) * X.mass μ H := by ring
    _ ≤ X.play μ σ' (N - H.length) H + hi H σ' * X.mass μ H + (m' + lo H σ) * X.mass μ H := add_le_add h.above le_rfl
    _ = _ := by ring

omit [Countable O] [IsFiniteMeasure μ] in
/-- Against the agent followed now: errors are charged only where the agent changes. -/
lemma against_current (hK : Keeps N P F margin) (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.Within μ N F lo hi (s :: G) (P (s :: G)) (P G)) :
    ∀ n H, H.length + n = N → X.play μ (fun G => P G G) n H + X.switches μ P margin n H ≤
      X.play μ (P H) n H + X.switches μ P (fun G => lo G (P G) + hi G (P G.tail)) n H
  | 0, _, _ => le_rfl
  | 1, _, _ => le_rfl
  | n + 2, H, hn => by
    rw [play, play, switches, switches, add_assoc, add_assoc, ← CompleteLattice.summable.tsum_add CompleteLattice.summable, ← CompleteLattice.summable.tsum_add CompleteLattice.summable]
    refine add_le_add le_rfl (tsum_le_tsum fun o => ?_)
    set G := (P H H, o) :: H with hG
    have hl : G.length + (n + 1) = N := by simp [hG]; omega
    have ih := against_current hK hE (n + 1) G hl
    by_cases h : P G = P H
    · rw [ite_eq_left h, ite_eq_left h, zero_add, zero_add, ← h]; exact ih
    · rw [ite_eq_right h, ite_eq_right h]
      have h1 := step_down (hE _ H (by change G.length < N; omega) h) (m := margin G) (m' := 0) (by simpa using (hK _ H (by change G.length < N; omega)).resolve_left h)
      rw [show N - G.length = n + 1 by omega, zero_add] at h1
      change X.play μ (P G) (n + 1) G + margin G * X.mass μ G ≤ X.play μ (P H) (n + 1) G + (lo G (P G) + hi G (P H)) * X.mass μ G at h1
      calc _ = X.play μ (fun G => P G G) (n + 1) G + X.switches μ P margin (n + 1) G + margin G * X.mass μ G := by ring
        _ ≤ X.play μ (P G) (n + 1) G + X.switches μ P (fun G => lo G (P G) + hi G (P G.tail)) (n + 1) G + margin G * X.mass μ G := add_le_add ih le_rfl
        _ = X.play μ (P G) (n + 1) G + margin G * X.mass μ G + X.switches μ P (fun G => lo G (P G) + hi G (P G.tail)) (n + 1) G := by ring
        _ ≤ X.play μ (P H) (n + 1) G + (lo G (P G) + hi G (P H)) * X.mass μ G + X.switches μ P (fun G => lo G (P G) + hi G (P G.tail)) (n + 1) G := add_le_add h1 le_rfl
        _ = _ := by change _ = _ + ((lo G (P G) + hi G (P H)) * X.mass μ G + _); ring

omit [Countable O] [IsFiniteMeasure μ] in
/-- **Errors are charged once at the start and then only where the rule changes agent.** After any history `H` with `n` episodes to go, against any `σ` whose forecast at `H` is at most `m` below that of the agent in use:
loss of the rule, and the margins of its later changes, ≤ loss of `σ` from there, `m`, how much the forecast of the agent in use is too low and that of `σ` too high at `H`, and at each later change how much the
forecast of the new agent is too low and that of the old one too high. All means are over the rule's own path. -/
theorem rough_rollout (hK : Keeps N P F margin) (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.Within μ N F lo hi (s :: G) (P (s :: G)) (P G))
    {n : ℕ} {H : List (I × O)} (hn : H.length + n = N) {σ : List (I × O) → I} {m : ℝ≥0∞} (hσ : X.Within μ N F lo hi H (P H) σ) (hF : F H (P H) ≤ F H σ + m) :
    X.play μ (fun G => P G G) n H + X.switches μ P margin n H ≤
      X.play μ σ n H + (m + (lo H (P H) + hi H σ)) * X.mass μ H + X.switches μ P (fun G => lo G (P G) + hi G (P G.tail)) n H := by
  refine (against_current hK hE n H hn).trans (add_le_add ?_ le_rfl)
  have h := step_down hσ (m := 0) (m' := m) (by simpa using hF)
  rwa [zero_mul, add_zero, show N - H.length = n by omega] at h

omit [Countable O] [IsFiniteMeasure μ] in
/-- If every change of agent is a true gain, the rule loses at most what the agent of the start loses. -/
lemma true_gains (h : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.play μ (P (s :: G)) (N - (s :: G).length) (s :: G) ≤ X.play μ (P G) (N - (s :: G).length) (s :: G)) :
    ∀ n H, H.length + n = N → X.play μ (fun G => P G G) n H ≤ X.play μ (P H) n H
  | 0, _, _ => le_rfl
  | n + 1, H, hn => by
    rw [play, play]
    refine add_le_add le_rfl (tsum_le_tsum fun o => ?_)
    refine (true_gains h n _ (by simp; omega)).trans ?_
    by_cases h1 : P ((P H H, o) :: H) = P H
    · rw [h1]
    by_cases h2 : n = 0
    · subst h2; exact le_rfl
    have h3 := h (P H H, o) H (by simp; omega) h1
    rwa [show N - ((P H H, o) :: H).length = n by simp; omega] at h3

omit [Countable O] [IsFiniteMeasure μ] in
/-- **Forecasts right up to a factor.** `F` is within the factor `ρ` of the true loss, either way. The rule starts with a least forecast and changes agent only for one whose forecast is lower by the factor `ρ ^ 2`.
Then it loses at most `ρ ^ 2` times what any agent of the library loses, however long the life. -/
theorem ratio_rollout {ρ : ℝ≥0∞} (h0 : ρ ≠ 0) (ht : ρ ≠ ⊤) {Lib : Set (List (I × O) → I)}
    (hK : ∀ s G, (s :: G).length < N → P (s :: G) = P G ∨ ρ ^ 2 * F (s :: G) (P (s :: G)) ≤ F (s :: G) (P G))
    (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.play μ (P (s :: G)) (N - (s :: G).length) (s :: G) ≤ ρ * (F (s :: G) (P (s :: G)) * X.mass μ (s :: G)) ∧
      F (s :: G) (P G) * X.mass μ (s :: G) ≤ ρ * X.play μ (P G) (N - (s :: G).length) (s :: G))
    (h1 : X.play μ (P []) N [] ≤ ρ * (F [] (P []) * X.mass μ [])) (h2 : ∀ σ ∈ Lib, F [] σ * X.mass μ [] ≤ ρ * X.play μ σ N []) (hF : ∀ σ ∈ Lib, F [] (P []) ≤ F [] σ)
    {σ : List (I × O) → I} (hσ : σ ∈ Lib) : X.play μ (fun H => P H H) N [] ≤ ρ ^ 2 * X.play μ σ N [] := by
  refine (true_gains (N := N) (P := P) (fun s G hl hc => ?_) N [] (by simp)).trans ?_
  · obtain ⟨h3, h4⟩ := hE s G hl hc
    have h5 := (hK s G hl).resolve_left hc
    refine (ENNReal.mul_le_mul_iff_right h0 ht).1 ?_
    calc _ ≤ ρ * (ρ * (F (s :: G) (P (s :: G)) * X.mass μ (s :: G))) := mul_le_mul_right h3 _
      _ = ρ ^ 2 * F (s :: G) (P (s :: G)) * X.mass μ (s :: G) := by ring
      _ ≤ F (s :: G) (P G) * X.mass μ (s :: G) := mul_le_mul_left h5 _
      _ ≤ _ := h4
  · calc _ ≤ ρ * (F [] σ * X.mass μ []) := h1.trans (mul_le_mul_right (mul_le_mul_left (hF σ hσ) _) _)
      _ ≤ ρ * (ρ * X.play μ σ N []) := mul_le_mul_right (h2 σ hσ) _
      _ = _ := by ring

omit [Countable O] in
lemma switches_mono {c c' : List (I × O) → ℝ≥0∞} (h : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → c (s :: G) ≤ c' (s :: G)) :
    ∀ n H, H.length + n = N → X.switches μ P c n H ≤ X.switches μ P c' n H
  | 0, _, _ => le_rfl
  | 1, _, _ => le_rfl
  | n + 2, H, hn => by
    rw [switches, switches]
    refine tsum_le_tsum fun o => add_le_add ?_ (switches_mono h (n + 1) _ (by simp; omega))
    split_ifs with h1
    · exact le_rfl
    · gcongr; exact h _ H (by simp; omega) h1

/-- A sum over at most `N - 1` changes. -/
lemma switches_le {c : ℝ≥0∞} : ∀ n H, X.switches μ P (fun _ => c) n H ≤ (n - 1 : ℕ) * (c * X.mass μ H)
  | 0, _ => zero_le
  | 1, _ => zero_le
  | n + 2, H => by
    rw [switches]
    calc _ ≤ ∑' o, (c * X.mass μ ((P H H, o) :: H) + n * (c * X.mass μ ((P H H, o) :: H))) :=
          tsum_le_tsum fun o => add_le_add (by split_ifs; exacts [zero_le, le_rfl]) (by simpa using switches_le (n + 1) _)
      _ = _ := by
        rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, mass_split]
        simp only [Nat.add_succ_sub_one]; push_cast; ring

/-- **With a margin of twice the error the charge does not grow with the life.** Forecasts are off by at most `e` either way, at the start for the agents of the library and at a change for the two agents
concerned. The rule starts with a least forecast and changes agent only for one that is lower by `2 e`. It loses at most `2 e` more than any agent of the library. -/
theorem margin_rollout {e : ℝ≥0∞} (he : e ≠ ⊤) (hK : Keeps N P F fun _ => 2 * e) {Lib : Set (List (I × O) → I)}
    (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.Within μ N F (fun _ _ => e) (fun _ _ => e) (s :: G) (P (s :: G)) (P G))
    (h0 : ∀ σ ∈ Lib, X.Within μ N F (fun _ _ => e) (fun _ _ => e) [] (P []) σ) (hF : ∀ σ ∈ Lib, F [] (P []) ≤ F [] σ) {σ : List (I × O) → I} (hσ : σ ∈ Lib) :
    X.play μ (fun H => P H H) N [] ≤ X.play μ σ N [] + 2 * e * μ Set.univ := by
  have h := rough_rollout hK hE (H := []) (n := N) (by simp) (h0 σ hσ) (m := 0) (by simpa using hF σ hσ)
  have hf : X.switches μ P (fun _ => 2 * e) N [] ≠ ⊤ := ((switches_le (c := 2 * e) N []).trans_lt (by
    rw [mass_nil]; exact ENNReal.mul_lt_top (ENNReal.natCast_lt_top _) (ENNReal.mul_lt_top (ENNReal.mul_lt_top (by simp) he.lt_top) (measure_lt_top _ _)))).ne
  rw [zero_add, ← two_mul, mass_nil] at h
  exact (ENNReal.add_le_add_iff_right hf).1 h

/-- Without a margin: `2 e` for the start and for every change, `2 e N` at most. -/
theorem no_margin {e : ℝ≥0∞} (hK : Keeps N P F fun _ => 0) {Lib : Set (List (I × O) → I)}
    (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.Within μ N F (fun _ _ => e) (fun _ _ => e) (s :: G) (P (s :: G)) (P G))
    (h0 : ∀ σ ∈ Lib, X.Within μ N F (fun _ _ => e) (fun _ _ => e) [] (P []) σ) (hF : ∀ σ ∈ Lib, F [] (P []) ≤ F [] σ) (hN : 0 < N) {σ : List (I × O) → I} (hσ : σ ∈ Lib) :
    X.play μ (fun H => P H H) N [] ≤ X.play μ σ N [] + N * (2 * e) * μ Set.univ := by
  have h := le_self_add.trans (rough_rollout hK hE (H := []) (n := N) (by simp) (h0 σ hσ) (m := 0) (by simpa using hF σ hσ))
  refine h.trans ?_
  rw [zero_add, ← two_mul, mass_nil, add_assoc]
  refine add_le_add le_rfl ((add_le_add le_rfl (switches_le N [])).trans (le_of_eq ?_))
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  rw [mass_nil, Nat.add_sub_cancel]; push_cast; ring

end Process

/-! ### What of the charge is unavoidable -/

namespace Fooled

/-- Every episode `true` loses `r` and `false` loses nothing, if `on` says so for the number of the episode. Nothing is shown. -/
noncomputable def flat (r : Bool → ℕ → ℝ≥0∞) : Process Unit Bool Unit where
  p _ _ _ _ := 1
  g i H _ := r i H.length
  p_meas _ _ _ := measurable_const
  g_meas _ _ := measurable_const
  p_one _ _ _ := by simp

variable {r : Bool → ℕ → ℝ≥0∞}

lemma mass_one (H : List (Bool × Unit)) : (flat r).mass (Measure.dirac ()) H = 1 := by
  have : ∀ θ, (flat r).like H θ = 1 := fun θ => by
    induction H with
    | nil => rfl
    | cons s H ih => rw [Process.like, ih]; simp [flat]
  simp [Process.mass, this]

lemma toll_eq (i : Bool) (H : List (Bool × Unit)) : (flat r).toll (Measure.dirac ()) i H = r i H.length := by
  have := mass_one (r := r) H
  rw [Process.mass, lintegral_dirac] at this
  rw [Process.toll, lintegral_dirac, this, one_mul]; rfl

lemma play_succ (σ : List (Bool × Unit) → Bool) (n : ℕ) (H : List (Bool × Unit)) :
    (flat r).play (Measure.dirac ()) σ (n + 1) H = r (σ H) H.length + (flat r).play (Measure.dirac ()) σ n ((σ H, ()) :: H) := by
  rw [Process.play, toll_eq, tsum_fintype]; simp

/-- Practise `true` in episode `t` only, or never. -/
def onceAt : Option ℕ → List (Bool × Unit) → Bool
  | none, _ => false
  | some t, H => decide (H.length = t)

lemma once_play (a : ℝ≥0∞) (s : Option ℕ) : ∀ n H, (flat fun i _ => if i then a else 0).play (Measure.dirac ()) (onceAt s) n H =
    if ∃ t, s = some t ∧ H.length ≤ t ∧ t < H.length + n then a else 0
  | 0, H => by rw [Process.play, ite_eq_right]; rintro ⟨t, _, h⟩; omega
  | n + 1, H => by
    rw [play_succ, once_play a s n]
    cases s with
    | none => simp [onceAt]
    | some t =>
      by_cases h : H.length = t
      · subst h; simp [onceAt]
      · have h1 : (∃ t', some t = some t' ∧ ((onceAt (some t) H, ()) :: H).length ≤ t' ∧ t' < ((onceAt (some t) H, ()) :: H).length + n) ↔
            ∃ t', some t = some t' ∧ H.length ≤ t' ∧ t' < H.length + (n + 1) := by
          simp only [Option.some.injEq, exists_eq_left', List.length_cons]; omega
        simp only [h1]; simp [onceAt, h]

/-- **Without a margin the errors are paid in every episode.** One process, `N` episodes, a library of agents one of which loses nothing, forecasts all within `e`. Every rule that follows, afresh in every episode,
the agent of the library with the least forecast loses `a N`, for `a` as close to `2 e` as one likes. The forecasts are never tied for the least. -/
theorem every_episode {e a : ℝ≥0∞} (h1 : e ≤ a) (h2 : a < 2 * e) (N : ℕ) : ∃ (X : Process Unit Bool Unit) (Lib : Set (List (Bool × Unit) → Bool)) (F : List (Bool × Unit) → (List (Bool × Unit) → Bool) → ℝ≥0∞),
    (∀ H, H.length < N → ∀ σ ∈ Lib, ∀ σ' ∈ Lib, X.Within (Measure.dirac ()) N F (fun _ _ => e) (fun _ _ => e) H σ σ') ∧ (∃ σ ∈ Lib, X.play (Measure.dirac ()) σ N [] = 0) ∧
    ∀ P : List (Bool × Unit) → List (Bool × Unit) → Bool, (∀ H, P H ∈ Lib) → (∀ H, H.length < N → ∀ σ ∈ Lib, F H (P H) ≤ F H σ) → X.play (Measure.dirac ()) (fun H => P H H) N [] = N * a := by
  let F : List (Bool × Unit) → (List (Bool × Unit) → Bool) → ℝ≥0∞ := fun H σ => if σ H then a - e else e
  have ha : a ≠ ⊤ := (h2.trans_le le_top).ne
  have h3 : a - e < e := ENNReal.sub_lt_of_lt_add h1 (by rwa [← two_mul])
  have h4 : a ≤ e + e := by rw [← two_mul]; exact h2.le
  have hsome : ∀ s H, onceAt s H = true ↔ s = some H.length := fun s H => by
    cases s with
    | none => simp [onceAt]
    | some t => simp [onceAt, eq_comm]
  have hmem : ∀ H : List (Bool × Unit), H.length < N → onceAt (some H.length) ∈ Set.range onceAt := fun H _ => ⟨_, rfl⟩
  refine ⟨flat fun i _ => if i then a else 0, Set.range onceAt, F, ?_, ⟨onceAt none, ⟨_, rfl⟩, by rw [once_play]; simp⟩, ?_⟩
  · rintro H hH _ ⟨s, rfl⟩ _ ⟨s', rfl⟩
    constructor
    · rw [mass_one, mul_one, once_play]
      by_cases h : onceAt s H = true
      · simp only [F, h, ite_true]; rw [tsub_add_cancel_of_le h1]; split_ifs; exacts [le_rfl, zero_le]
      · simp only [F, h, Bool.false_eq_true, ite_false]; split_ifs; exacts [h4, zero_le]
    · rw [mass_one, mul_one, mul_one, once_play]
      by_cases h : onceAt s' H = true
      · rw [ite_eq_left ⟨H.length, (hsome _ _).1 h, le_rfl, by omega⟩]
        simp only [F, h, ite_true]; exact tsub_le_self.trans le_self_add
      · simp only [F, h, Bool.false_eq_true, ite_false]; exact le_add_self
  · intro P hP hb
    have key : ∀ n (H : List (Bool × Unit)), H.length + n = N → (flat fun i _ => if i then a else 0).play (Measure.dirac ()) (fun H => P H H) n H = n * a := by
      intro n; induction n with
      | zero => intro H _; simp [Process.play]
      | succ n ih =>
        intro H hH
        have h5 := hb H (by omega) _ (hmem H (by omega))
        have h6 : onceAt (some H.length) H = true := (hsome _ _).2 rfl
        have h7 : P H H = true := by
          by_contra h
          simp only [F, h, h6, ite_false, ite_true] at h5
          exact absurd h5 (not_le.2 h3)
        rw [play_succ, ih _ (by simp; omega)]
        simp only [h7, ite_true]; push_cast; ring
    exact key N [] (by simp)

/-- **The charge at the start stays.** Two processes with the same forecasts, all within `e`. Whatever an agent does, in one of the two it loses at least `2 e` more than the better of two constant agents, which loses
nothing. So `2 e` cannot be made smaller by any use of the forecasts. -/
theorem start_charge (e : ℝ≥0∞) {N : ℕ} (hN : 0 < N) : ∃ (X : Bool → Process Unit Bool Unit) (F : List (Bool × Unit) → (List (Bool × Unit) → Bool) → ℝ≥0∞),
    (∀ b H i j, (X b).Within (Measure.dirac ()) N F (fun _ _ => e) (fun _ _ => e) H (fun _ => i) (fun _ => j)) ∧
    (∀ b i H θ o, (X b).p i H θ o = 1) ∧ ∀ r : List (Bool × Unit) → Bool, ∃ b, 2 * e ≤ (X b).play (Measure.dirac ()) r N [] ∧ (X b).play (Measure.dirac ()) (fun _ => !b) N [] = 0 := by
  have hc : ∀ b i n H, (flat fun j t => if j = b ∧ t = 0 then 2 * e else 0).play (Measure.dirac ()) (fun _ => i) n H = if i = b ∧ H = [] ∧ 0 < n then 2 * e else 0 := by
    intro b i n; induction n with
    | zero => intro H; simp [Process.play]
    | succ n ih => intro H; rw [play_succ, ih]; simp
  refine ⟨fun b => flat fun j t => if j = b ∧ t = 0 then 2 * e else 0, fun H _ => if H = [] then e else 0, fun b H i j => ⟨?_, ?_⟩, fun _ _ _ _ _ => rfl, fun r => ⟨r [], ?_, ?_⟩⟩
  · rw [mass_one, mul_one, hc]
    by_cases h : H = []
    · simp only [h, ite_true, ← two_mul]; split_ifs; exacts [le_rfl, zero_le]
    · simp [h]
  · rw [mass_one, mul_one, mul_one]; refine le_trans ?_ le_add_self; split_ifs; exacts [le_rfl, zero_le]
  · obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
    rw [play_succ]; simp
  · rw [hc]; simp

end Fooled

/-! ### Rollout does not put short plans together -/

namespace Fallback

/-- Five skills. -/
inductive Pick
  | cheap (i : Fin 3)
  | safe
  | dear

/-- One of the three cheap skills works, and a single practice shows whether it does: no loss if so, else 1. `safe` loses 1 in every episode. `dear` loses `c` once and is free from then on. -/
noncomputable def shop (c : ℝ≥0∞) : Process (Fin 3) Pick Bool where
  p a _ θ o := if o = (match a with | .cheap i => decide (θ = i) | _ => true) then 1 else 0
  g a H θ := match a with | .cheap i => if θ = i then 0 else 1 | .safe => 1 | .dear => if ∃ e ∈ H, e.1 = .dear then 0 else c
  p_meas _ _ _ := measurable_of_countable _
  g_meas _ _ := measurable_of_countable _
  p_one _ _ _ := (tsum_eq_single _ fun _ h => ite_eq_right h).trans (ite_eq_left rfl)

/-- Which one works is a fair draw. -/
noncomputable def draw : Measure (Fin 3) := (3⁻¹ : ℝ≥0∞) • Measure.count

lemma draw_int (φ : Fin 3 → ℝ≥0∞) : ∫⁻ θ, φ θ ∂draw = 3⁻¹ * (φ 0 + φ 1 + φ 2) := by
  rw [draw, lintegral_smul_measure, lintegral_count, tsum_fintype, Fin.sum_univ_three]; rfl

instance : IsProbabilityMeasure draw := ⟨by
  have h := draw_int fun _ => 1
  rw [lintegral_one] at h
  rw [h, show (1 : ℝ≥0∞) + 1 + 1 = 3 by norm_num, ENNReal.inv_mul_cancel (by norm_num) (by norm_num)]⟩

/-- Try cheap skill `i`; once it failed fall back on the safe one. -/
noncomputable def tryOne (i : Fin 3) (H : List (Pick × Bool)) : Pick := if (Pick.cheap i, false) ∈ H then .safe else .cheap i

/-- Try the cheap skills in turn. -/
noncomputable def inTurn (H : List (Pick × Bool)) : Pick := if (Pick.cheap 0, false) ∈ H then if (Pick.cheap 1, false) ∈ H then .cheap 2 else .cheap 1 else .cheap 0

variable {c : ℝ≥0∞}

lemma try_ge (i : Fin 3) : ∀ n H, n * ∫⁻ θ, (shop c).like H θ * (if θ = i then 0 else 1) ∂draw ≤ (shop c).play draw (tryOne i) n H
  | 0, _ => by simp
  | n + 1, H => by
    rw [Process.play, Process.toll]
    calc _ = ∫⁻ θ, (shop c).like H θ * (if θ = i then 0 else 1) ∂draw + ∑' o, n * ∫⁻ θ, (shop c).like ((tryOne i H, o) :: H) θ * (if θ = i then 0 else 1) ∂draw := by
          rw [ENNReal.tsum_mul_left, Process.split _ _ (measurable_of_countable _)]; push_cast; ring
      _ ≤ _ := by
        refine add_le_add (lintegral_mono fun θ => mul_le_mul_right ?_ _) (tsum_le_tsum fun o => try_ge i n _)
        by_cases h : (Pick.cheap i, false) ∈ H
        · simp only [tryOne, h, ite_true, shop]; split_ifs; exacts [zero_le, le_rfl]
        · simp only [tryOne, h, ite_false, shop]; exact le_rfl

lemma dear_le : ∀ n H, (shop c).play draw (fun _ => Pick.dear) n H ≤ (if ∃ e ∈ H, e.1 = Pick.dear then 0 else c) * (shop c).mass draw H
  | 0, _ => zero_le
  | n + 1, H => by
    rw [Process.play, Process.toll]
    have h : ∑' o, (shop c).play draw (fun _ => Pick.dear) n ((Pick.dear, o) :: H) ≤ 0 := by
      refine (tsum_le_tsum fun o => dear_le n _).trans (le_of_eq ?_)
      simp
    refine (add_le_add le_rfl h).trans (le_of_eq ?_)
    rw [add_zero, Process.mass, ← lintegral_const_mul _ (Process.like_meas H)]
    exact lintegral_congr fun θ => mul_comm _ _

/-- What is still to be lost by trying in turn. -/
noncomputable def still (H : List (Pick × Bool)) (θ : Fin 3) : ℝ≥0∞ :=
  (if (Pick.cheap 0, false) ∈ H ∨ θ = 0 then 0 else 1) + if (Pick.cheap 1, false) ∈ H ∨ θ ≠ 2 then 0 else 1

lemma failed {i : Fin 3} : ∀ {H : List (Pick × Bool)}, (Pick.cheap i, false) ∈ H → (shop c).like H i = 0
  | e :: H, h => by
    rw [Process.like]
    rcases List.mem_cons.1 h with rfl | h
    · simp [shop]
    · rw [failed h, zero_mul]

lemma turn_le : ∀ n H, (shop c).play draw inTurn n H ≤ ∫⁻ θ, (shop c).like H θ * still H θ ∂draw
  | 0, _ => zero_le
  | n + 1, H => by
    rw [Process.play, Process.toll]
    refine (add_le_add le_rfl (tsum_le_tsum fun o => turn_le n _)).trans ?_
    rw [← lintegral_tsum fun o => (measurable_of_countable _).aemeasurable, ← lintegral_add_left (measurable_of_countable _)]
    refine lintegral_mono fun θ => ?_
    rw [tsum_bool]
    simp only [Process.like, mul_assoc, ← mul_add]
    by_cases h0 : (Pick.cheap 0, false) ∈ H <;> by_cases h1 : (Pick.cheap 1, false) ∈ H
    · have := failed (c := c) h0; have := failed (c := c) h1
      fin_cases θ <;> simp_all [inTurn, still, shop]
    · have := failed (c := c) h0
      fin_cases θ <;> simp_all [inTurn, still, shop]
    · have := failed (c := c) h1
      fin_cases θ <;> simp_all [inTurn, still, shop]
    · fin_cases θ <;> simp_all [inTurn, still, shop]

/-- **Rollout over plans that try one thing and fall back.** Library: stay with the safe skill, stay with the dear one, or try one cheap skill and fall back on the safe one if it fails. With exact values, in a life of `N`
episodes, rollout loses at least `c`, for any `c < 2 N / 3`. Trying the cheap skills in turn loses at most 1 in the mean. -/
theorem fallback_fails {N : ℕ} (hc : 3 * c < 2 * N) {P : List (Pick × Bool) → List (Pick × Bool) → Pick}
    (hP : ∀ H, P H ∈ insert (fun _ => Pick.safe) (insert (fun _ => Pick.dear) (Set.range tryOne)))
    (best : ∀ H, H.length < N → ∀ σ ∈ insert (fun _ => Pick.safe) (insert (fun _ => Pick.dear) (Set.range tryOne)),
      (shop c).play draw (P H) (N - H.length) H ≤ (shop c).play draw σ (N - H.length) H) :
    c ≤ (shop c).play draw (fun H => P H H) N [] ∧ (shop c).play draw inTurn N [] ≤ 1 := by
  have hN : 0 < N := by rcases Nat.eq_zero_or_pos N with rfl | h; exacts [absurd hc (by simp), h]
  have h3 : (3 : ℝ≥0∞)⁻¹ * 3 = 1 := ENNReal.inv_mul_cancel (by norm_num) (by norm_num)
  have hlt : c < N * (3⁻¹ * 2) := by
    refine (ENNReal.mul_lt_mul_iff_right (a := 3) (by norm_num) (by norm_num)).1 (hc.trans_le (le_of_eq ?_))
    calc (2 : ℝ≥0∞) * N = 3⁻¹ * 3 * (2 * N) := by rw [h3, one_mul]
      _ = _ := by ring
  constructor
  · have hd : (shop c).play draw (fun _ => Pick.dear) N [] ≤ c := (dear_le N []).trans (by simp [Process.mass_nil])
    have hb := (by simpa using best [] hN _ (Set.mem_insert_of_mem _ (Set.mem_insert _ _)) : (shop c).play draw (P []) N [] ≤ _).trans hd
    have hfirst : P [] = fun _ => Pick.dear := by
      rcases hP [] with h | h | ⟨i, h⟩
      · exfalso
        have h1 : ∀ (n : ℕ) H, (n : ℝ≥0∞) * (shop c).mass draw H ≤ (shop c).play draw (fun _ => Pick.safe) n H := by
          intro n; induction n with
          | zero => intro H; simp
          | succ n ih =>
            intro H
            rw [Process.play, Process.toll]
            refine le_trans (le_of_eq ?_) (add_le_add le_rfl (tsum_le_tsum fun o => ih _))
            rw [ENNReal.tsum_mul_left, Process.mass_split]; simp [shop, Process.mass]; ring
        have h2 := (h1 N []).trans (h ▸ hb)
        rw [Process.mass_nil, measure_univ, mul_one] at h2
        have h4 : (3⁻¹ : ℝ≥0∞) * 2 ≤ 1 := by rw [← h3]; gcongr; norm_num
        exact absurd (h2.trans_lt hlt) (not_lt.2 (by simpa using mul_le_mul_right h4 (N : ℝ≥0∞)))
      · exact h
      · exfalso
        have h2 := (try_ge i N []).trans (h ▸ hb)
        rw [draw_int] at h2
        have h4 : (3⁻¹ : ℝ≥0∞) * ((shop c).like [] 0 * (if (0 : Fin 3) = i then 0 else 1) + (shop c).like [] 1 * (if (1 : Fin 3) = i then 0 else 1) + (shop c).like [] 2 * (if (2 : Fin 3) = i then 0 else 1)) = 3⁻¹ * 2 := by
          congr 1; fin_cases i <;> simp [Process.like] <;> norm_num
        rw [h4] at h2; exact absurd h2 (not_le.2 hlt)
    obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
    rw [Process.play]; simp only [hfirst]
    refine le_trans (le_of_eq ?_) le_self_add
    simp [Process.toll, shop, Process.like]
  · refine (turn_le N []).trans (le_of_eq ?_)
    rw [draw_int]; simp [Process.like, still]; rw [show (1 : ℝ≥0∞) + (1 + 1) = 3 by norm_num, h3]

end Fallback

/-! ### Rules without any forecast -/

namespace Shares
variable {Ω I O : Type*} {ℓ : O → ℝ≥0∞} {y : I → ℕ → Ω → O} {ω : Ω}

/-- What member `i` has lost in `H`, added up from the outcomes. -/
noncomputable def lost (ℓ : O → ℝ≥0∞) (i : I) : List (I × O) → ℝ≥0∞
  | [] => 0
  | e :: H => lost ℓ i H + if e.1 = i then ℓ e.2 else 0

lemma lost_eq (i : I) : ∀ H : List (I × O), fits y ω H → lost ℓ i H = ∑ k ∈ Finset.range (tries i H), ℓ (y i k ω)
  | [], _ => by simp [lost, tries]
  | e :: H, h => by
    rw [lost, tries, lost_eq i H h.1]
    by_cases h1 : e.1 = i
    · subst h1; rw [ite_eq_left rfl, ite_eq_left rfl, Finset.sum_range_succ, h.2]
    · simp [h1]

lemma lost_mono (i : I) {H G : List (I × O)} (hH : fits y ω H) (hG : fits y ω G) (h : tries i H ≤ tries i G) : lost ℓ i H ≤ lost ℓ i G := by
  rw [lost_eq i H hH, lost_eq i G hG]; exact Finset.sum_le_sum_of_subset (Finset.range_mono h)

variable [Fintype I]

lemma lost_sum (σ : List (I × O) → I) (ω : Ω) (t : ℕ) : ∑ i, lost ℓ i (hist y σ ω t) = ∑ s ∈ Finset.range t, paid y (fun i k ω => ℓ (y i k ω)) σ ω s := by
  induction t with
  | zero => simp [hist, lost]
  | succ t ih => rw [Finset.sum_range_succ, ← ih, hist]; simp [lost, Finset.sum_add_distrib, paid]

/-- Before episode `N` some member has been practised less often than `σ` practises it in `N` episodes. -/
lemma fewer_tries {H : List (I × O)} {N : ℕ} (hN : H.length < N) (σ : List (I × O) → I) (ω : Ω) : ∃ i, tries i H < tries i (hist y σ ω N) := by
  obtain ⟨i, -, hi⟩ : ∃ i ∈ Finset.univ, tries i H < tries i (hist y σ ω N) :=
    Finset.exists_lt_of_sum_lt (by rw [sum_tries, sum_tries, hist_length]; exact hN)
  exact ⟨i, hi⟩

/-- Loss of the run of member `i` that is going on after `k` practices. -/
noncomputable def run (ℓ : O → ℝ≥0∞) (ended : O → Prop) (o : ℕ → O) : ℕ → ℝ≥0∞
  | 0 => 0
  | k + 1 => if ended (o k) then 0 else run ℓ ended o k + ℓ (o k)

/-- The rule. A member works in runs; `ended` says that a run has ended, `b i` is a budget that no run of member `i` exceeds, `w i` its share. The rule stays with a member until its run is over. Then it takes the
member for which (loss so far and one more budget) / share is least. Nothing is forecast. -/
structure Rule (ℓ : O → ℝ≥0∞) (ended : O → Prop) (b w : I → ℝ≥0∞) (R : List (I × O) → I) : Prop where
  stay : ∀ e H, ¬ ended e.2 → R (e :: H) = e.1
  least : ∀ H, (∀ e ∈ H.head?, ended e.2) → ∀ j, (lost ℓ (R H) H + b (R H)) / w (R H) ≤ (lost ℓ j H + b j) / w j

omit [Fintype I] in
theorem rule_exists [Finite I] [Nonempty I] (ℓ : O → ℝ≥0∞) (ended : O → Prop) (b w : I → ℝ≥0∞) : ∃ R, Rule ℓ ended b w R := by
  have h1 := fun H : List (I × O) => Finite.exists_min fun j => (lost ℓ j H + b j) / w j
  choose best hbest using h1
  refine ⟨fun H => match H with | [] => best [] | e :: G => if ended e.2 then best (e :: G) else e.1, fun e H h => ite_eq_right h, fun H h j => ?_⟩
  cases H with
  | nil => exact hbest [] j
  | cons e G =>
    have h2 : ended e.2 := h e (by simp)
    simp only [h2, ite_true]; exact hbest _ j

variable {ended : O → Prop} {b w : I → ℝ≥0∞} {R σ : List (I × O) → I} {N : ℕ}

/-- **Fixed shares, no forecast, any world, any agent.** The shares `w` add up to at most 1. If for each member that `σ` uses in its `N` episodes the loss of `σ` with it, and one budget, is at most `D w i`,
then the rule loses at most `D` in `N` episodes. This holds in every world, so whatever the prior and however the members' courses hang together. -/
theorem shares (hR : Rule ℓ ended b w R) (hw : ∀ i, w i ≠ 0) (hw1 : ∑ i, w i ≤ 1) (hb : ∀ i, b i ≠ ⊤) (hrun : ∀ i k, run ℓ ended (fun k => y i k ω) k + ℓ (y i k ω) ≤ b i) {D : ℝ≥0∞}
    (hD : ∀ i, tries i (hist y σ ω N) ≠ 0 → lost ℓ i (hist y σ ω N) + b i ≤ D * w i) :
    ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ≤ D := by
  have hwt : ∀ i, w i ≠ ⊤ := fun i => ((Finset.single_le_sum (f := w) (fun _ _ => zero_le) (Finset.mem_univ i)).trans hw1 |>.trans_lt ENNReal.one_lt_top).ne
  have key : ∀ t ≤ N, (∀ j, lost ℓ j (hist y R ω t) ≤ D * w j) ∧
      ∀ e ∈ (hist y R ω t).head?, ¬ ended e.2 → lost ℓ e.1 (hist y R ω t) + b e.1 ≤ D * w e.1 + run ℓ ended (fun k => y e.1 k ω) (tries e.1 (hist y R ω t)) := by
    intro t; induction t with
    | zero => intro _; exact ⟨fun j => by simp [hist, lost], fun e he => by simp [hist] at he⟩
    | succ t ih =>
      intro ht
      obtain ⟨h1, h2⟩ := ih (by omega)
      set H := hist y R ω t with hH
      set j := R H with hj
      set o := y j (tries j H) ω with ho
      have hs : hist y R ω (t + 1) = (j, o) :: H := rfl
      have hbud : lost ℓ j H + b j ≤ D * w j + run ℓ ended (fun k => y j k ω) (tries j H) := by
        by_cases hh : ∀ e ∈ H.head?, ended e.2
        · obtain ⟨i, hi⟩ := fewer_tries (H := H) (N := N) (by rw [hH, hist_length]; omega) σ ω (y := y)
          have h3 := hR.least H hh i
          have h4 : lost ℓ i H + b i ≤ D * w i := (add_le_add (lost_mono i (fits_hist t) (fits_hist N) hi.le) le_rfl).trans (hD i (by omega))
          have h5 : (lost ℓ j H + b j) / w j ≤ D := h3.trans (ENNReal.div_le_of_le_mul h4)
          exact ((ENNReal.div_le_iff (hw j) (hwt j)).1 h5).trans le_self_add
        · push Not at hh
          obtain ⟨e, he, ho'⟩ := hh
          have h3 := h2 e he ho'
          have h4 : j = e.1 := by
            rw [hj]; generalize H = G at he ⊢
            cases G with
            | nil => simp at he
            | cons s G => simp only [List.head?_cons, Option.mem_def, Option.some.injEq] at he; subst he; exact hR.stay _ _ ho'
          rwa [h4]
      have hl : lost ℓ j ((j, o) :: H) = lost ℓ j H + ℓ o := by simp [lost]
      have ht' : tries j ((j, o) :: H) = tries j H + 1 := by simp [tries]
      rw [hs]
      constructor
      · intro i
        by_cases hi : i = j
        · subst hi
          have h3 := hrun j (tries j H)
          have h4 : lost ℓ j H + ℓ o + b j ≤ D * w j + b j := by
            calc _ = lost ℓ j H + b j + ℓ o := by ring
              _ ≤ D * w j + run ℓ ended (fun k => y j k ω) (tries j H) + ℓ o := add_le_add hbud le_rfl
              _ = D * w j + (run ℓ ended (fun k => y j k ω) (tries j H) + ℓ o) := by ring
              _ ≤ _ := add_le_add le_rfl h3
          rw [hl]; exact (ENNReal.add_le_add_iff_right (hb j)).1 h4
        · rw [lost, ite_eq_right (Ne.symm hi), add_zero]; exact h1 i
      · intro e he ho'
        simp only [List.head?_cons, Option.mem_def, Option.some.injEq] at he
        subst he
        change lost ℓ j ((j, o) :: H) + b j ≤ D * w j + run ℓ ended (fun k => y j k ω) (tries j ((j, o) :: H))
        rw [hl, ht', run, ite_eq_right ho']
        calc _ = lost ℓ j H + b j + ℓ o := by ring
          _ ≤ D * w j + run ℓ ended (fun k => y j k ω) (tries j H) + ℓ o := add_le_add hbud le_rfl
          _ = _ := by ring
  rw [← lost_sum]
  calc _ ≤ ∑ i, D * w i := Finset.sum_le_sum fun i _ => (key N le_rfl).1 i
    _ = D * ∑ i, w i := by rw [Finset.mul_sum]
    _ ≤ D * 1 := by gcongr
    _ = D := mul_one _

/-- **Against one member.** The rule loses at most (loss of member `i` alone, and one budget of it) / (its share). -/
theorem against_member (hR : Rule ℓ ended b w R) (hw : ∀ i, w i ≠ 0) (hw1 : ∑ i, w i ≤ 1) (hb : ∀ i, b i ≠ ⊤) (hrun : ∀ i k, run ℓ ended (fun k => y i k ω) k + ℓ (y i k ω) ≤ b i) (i : I) :
    ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ≤ (∑ k ∈ Finset.range N, ℓ (y i k ω) + b i) / w i := by
  have hwt : ∀ i, w i ≠ ⊤ := fun i => ((Finset.single_le_sum (f := w) (fun _ _ => zero_le) (Finset.mem_univ i)).trans hw1 |>.trans_lt ENNReal.one_lt_top).ne
  have ht : ∀ j t, tries j (hist y (fun _ => i) ω t) = if j = i then t else 0 := by
    intro j t; induction t with
    | zero => simp [hist, tries]
    | succ t ih =>
      rw [tries_step, ih]
      by_cases h : j = i
      · simp [h]
      · simp [h, Ne.symm h]
  refine shares hR hw hw1 hb hrun (σ := fun _ => i) fun j hj => ?_
  rw [ht] at hj
  obtain rfl : j = i := by by_contra h; simp [h] at hj
  rw [ENNReal.div_mul_cancel (hw j) (hwt j), lost_eq j _ (fits_hist N), ht, ite_eq_left rfl]

lemma div_card (x : ℝ≥0∞) [Nonempty I] : x / (Fintype.card I : ℝ≥0∞)⁻¹ = Fintype.card I * x := by rw [ENNReal.div_eq_inv_mul, inv_inv]

lemma card_share [Nonempty I] : (∀ _ : I, (Fintype.card I : ℝ≥0∞)⁻¹ ≠ 0) ∧ ∑ _i : I, (Fintype.card I : ℝ≥0∞)⁻¹ ≤ 1 := by
  refine ⟨fun _ => by simp, le_of_eq ?_⟩
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ENNReal.mul_inv_cancel (by simp) (by simp)]

omit [Fintype I] in
/-- A run that ends as soon as it has lost `B` never loses more than `B + b`. -/
lemma budget_run {o : ℕ → O} {B b : ℝ≥0∞} (hb : ∀ k, ℓ (o k) ≤ b) (h : ∀ k, ¬ ended (o k) → run ℓ ended o k + ℓ (o k) < B) : ∀ k, run ℓ ended o k + ℓ (o k) ≤ B + b
  | 0 => by rw [run, zero_add]; exact (hb 0).trans le_add_self
  | k + 1 => by
    refine add_le_add ?_ (hb _)
    rw [run]; split_ifs with h1
    · exact zero_le
    · exact (h k h1).le

/-- **Skill and budget.** Member `(i, j)` practises skill `i` from the first weights until the run has lost `2 ^ j b`, then starts again from them; no episode loses more than `b`. Equal shares over the
`K (J + 1)` members: the rule loses at most `K (J + 1)` times what the best member loses, and once its budget. -/
theorem skill_budget [Nonempty I] {J : ℕ} {y : I × Fin (J + 1) → ℕ → Ω → O} {b : ℝ≥0∞} (hbt : b ≠ ⊤) {R : List ((I × Fin (J + 1)) × O) → I × Fin (J + 1)}
    (hR : Rule ℓ ended (fun a => (2 ^ a.2.val + 1) * b) (fun _ => (Fintype.card (I × Fin (J + 1)) : ℝ≥0∞)⁻¹) R) (hrun : ∀ a k, run ℓ ended (fun k => y a k ω) k + ℓ (y a k ω) ≤ (2 ^ a.2.val + 1) * b)
    (i : I) (j : Fin (J + 1)) :
    ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ≤ Fintype.card I * (J + 1) * (∑ k ∈ Finset.range N, ℓ (y (i, j) k ω) + (2 ^ j.val + 1) * b) := by
  have h := against_member (N := N) hR card_share.1 card_share.2 (fun a => ENNReal.mul_ne_top (by simp) hbt) hrun (i, j)
  refine h.trans (le_of_eq ?_)
  rw [div_card]; simp

/-- **If every skill keeps its own weights** and can be left after every practice, budgets are not needed. The rule practises a skill that has lost least so far. In every world it loses at most `K` times (what any
agent loses, and `b`), where no practice loses more than `b`. The other agent may go to and fro between skills and may know the world. -/
theorem least_lost [Nonempty I] (hR : ∀ H j, lost ℓ (R H) H ≤ lost ℓ j H) {b : ℝ≥0∞} (hbt : b ≠ ⊤) (hb : ∀ i k, ℓ (y i k ω) ≤ b) (σ : List (I × O) → I) (N : ℕ) :
    ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ≤ Fintype.card I * (∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t + b) := by
  have h0 := card_share (I := I)
  refine shares (ended := fun _ => True) (b := fun _ => b) (w := fun _ => (Fintype.card I : ℝ≥0∞)⁻¹) (σ := σ) ⟨fun _ _ h => absurd trivial h, fun H _ j => ?_⟩ h0.1 h0.2 (fun _ => hbt) (fun i k => ?_) fun i _ => ?_
  · exact ENNReal.div_le_div_right (add_le_add (hR H j) le_rfl) _
  · cases k <;> simpa [run] using hb i _
  · rw [mul_comm (Fintype.card I : ℝ≥0∞), mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), mul_one, ← lost_sum]
    exact add_le_add (Finset.single_le_sum (f := fun i => lost ℓ i (hist y σ ω N)) (fun _ _ => zero_le) (Finset.mem_univ i)) le_rfl

/-- The same in the mean over any prior, the Bayes optimum included. -/
theorem least_lost_mean [Nonempty I] [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] (hR : ∀ H j, lost ℓ (R H) H ≤ lost ℓ j H) {b : ℝ≥0∞} (hbt : b ≠ ⊤) (hb : ∀ i k ω, ℓ (y i k ω) ≤ b)
    (σ : List (I × O) → I) (N : ℕ) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ∂μ ≤ Fintype.card I * (∫⁻ ω, ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t ∂μ + b) := by
  refine (lintegral_mono fun ω => least_lost hR hbt (fun i k => hb i k ω) σ N).trans (le_of_eq ?_)
  rw [lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _), lintegral_add_right _ measurable_const]; simp

/-! ### A signal before the pay -/

/-- Skill `i` has shown its signal in `H`. -/
def seen (shown : O → Prop) (i : I) : List (I × O) → Prop
  | [] => False
  | e :: H => seen shown i H ∨ (e.1 = i ∧ shown e.2)

/-- What skill `i` lost before (`false`) or after (`true`) it had shown the signal. -/
noncomputable def part (ℓ : O → ℝ≥0∞) (shown : O → Prop) (after : Bool) (i : I) : List (I × O) → ℝ≥0∞
  | [] => 0
  | e :: H => part ℓ shown after i H + if e.1 = i ∧ (seen shown i H ↔ after = true) then ℓ e.2 else 0

/-- Two piles: skills that have shown the signal and skills that have not. As long as both have skills the same is spent on each pile, and within a pile on each skill: practise from the pile that has lost less, there
a skill that has lost least. The rule knows neither how soon a signal comes, nor how soon pay follows, nor whether signals can be trusted. -/
structure TwoPiles (ℓ : O → ℝ≥0∞) (shown : O → Prop) (R : List (I × O) → I) : Prop where
  within : ∀ H a, (seen shown (R H) H ↔ a = true) → ∀ j, (seen shown j H ↔ a = true) → part ℓ shown a (R H) H ≤ part ℓ shown a j H
  between : ∀ H a, (seen shown (R H) H ↔ a = true) → (∃ j, ¬ (seen shown j H ↔ a = true)) → ∑ i, part ℓ shown a i H ≤ ∑ i, part ℓ shown (!a) i H

theorem piles_exist [Nonempty I] (ℓ : O → ℝ≥0∞) (shown : O → Prop) : ∃ R : List (I × O) → I, TwoPiles ℓ shown R := by
  have key : ∀ H : List (I × O), ∃ r : I, ∀ a, (seen shown r H ↔ a = true) → (∀ j, (seen shown j H ↔ a = true) → part ℓ shown a r H ≤ part ℓ shown a j H) ∧
      ((∃ j, ¬ (seen shown j H ↔ a = true)) → ∑ i, part ℓ shown a i H ≤ ∑ i, part ℓ shown (!a) i H) := by
    intro H
    have pick : ∀ a, (∃ j, (seen shown j H ↔ a = true)) → ∃ r, (seen shown r H ↔ a = true) ∧ ∀ j, (seen shown j H ↔ a = true) → part ℓ shown a r H ≤ part ℓ shown a j H := by
      rintro a ⟨j, hj⟩
      obtain ⟨r, hr, h⟩ := Finset.exists_min_image (Finset.univ.filter fun j => (seen shown j H ↔ a = true)) (fun j => part ℓ shown a j H) ⟨j, by simpa using hj⟩
      exact ⟨r, by simpa using hr, fun j hj => h j (by simpa using hj)⟩
    have one : ∀ {r a a'}, (seen shown r H ↔ a = true) → (seen shown r H ↔ a' = true) → a' = a := by
      intro r a a' h h'; have := h.symm.trans h'; cases a <;> cases a' <;> simp_all
    by_cases h : ∃ a, (∃ j, (seen shown j H ↔ a = true)) ∧ ((∃ j, ¬ (seen shown j H ↔ a = true)) → ∑ i, part ℓ shown a i H ≤ ∑ i, part ℓ shown (!a) i H)
    · obtain ⟨a, h1, h2⟩ := h
      obtain ⟨r, hr, h3⟩ := pick a h1
      exact ⟨r, fun a' ha' => by obtain rfl := one hr ha'; exact ⟨h3, h2⟩⟩
    · exfalso
      push Not at h
      obtain ⟨j⟩ := ‹Nonempty I›
      have h1 : (seen shown j H ↔ (decide (seen shown j H)) = true) := by simp
      obtain ⟨⟨j', hj'⟩, h3⟩ := h _ ⟨j, h1⟩
      set a := decide (seen shown j H)
      have hflip : (seen shown j' H ↔ (!a) = true) := by
        cases ha : a <;> rw [ha] at hj' <;> simp at hj' ⊢ <;> tauto
      obtain ⟨-, h5⟩ := h _ ⟨j', hflip⟩
      rw [Bool.not_not] at h5
      exact absurd h3 (not_lt.2 h5.le)
  choose R hR using key
  exact ⟨R, ⟨fun H a h => (hR H a h).1, fun H a h => (hR H a h).2⟩⟩

variable {shown : O → Prop}

lemma parts (i : I) : ∀ H : List (I × O), part ℓ shown false i H + part ℓ shown true i H = lost ℓ i H
  | [] => by simp [part, lost]
  | e :: H => by
    rw [part, part, lost, ← parts i H]
    by_cases h1 : e.1 = i <;> by_cases h2 : seen shown i H <;> simp [h1, h2] <;> ring

lemma not_seen (i : I) : ∀ H : List (I × O), ¬ seen shown i H → part ℓ shown true i H = 0
  | [], _ => rfl
  | e :: H, h => by
    rw [seen, not_or] at h
    rw [part, not_seen i H h.1]; simp [h.1]

lemma seen_tape (i : I) : ∀ H : List (I × O), fits y ω H → (seen shown i H ↔ ∃ k < tries i H, shown (y i k ω))
  | [], _ => by simp [seen, tries]
  | e :: H, h => by
    rw [seen, seen_tape i H h.1, tries]
    constructor
    · rintro (⟨k, hk, h1⟩ | ⟨h1, h2⟩)
      · exact ⟨k, hk.trans_le (Nat.le_add_right _ _), h1⟩
      · subst h1; exact ⟨tries e.1 H, by simp, by rw [h.2]; exact h2⟩
    · rintro ⟨k, hk, h1⟩
      by_cases h2 : k < tries i H
      · exact Or.inl ⟨k, h2, h1⟩
      · by_cases h3 : e.1 = i
        · subst h3
          obtain rfl : k = tries e.1 H := by simp at hk; omega
          exact Or.inr ⟨rfl, by rw [← h.2]; exact h1⟩
        · simp [h3] at hk; exact absurd hk h2

/-- **Signals.** In a given world let `m` be such that every skill that `σ` uses shows the signal before `σ` has lost more than `m` with it, if `σ` loses more than `m` with it at all; let `F` be the number of skills that
show the signal within `N` practices, rightly or not; let no practice lose more than `b`. Then the rule loses at most `2 K (m + b) + 2 F (loss of σ + b) + 3 b`. -/
theorem signals (hR : TwoPiles ℓ shown R) {b m : ℝ≥0∞} (hb : ∀ i k, ℓ (y i k ω) ≤ b) (σ : List (I × O) → I) (N : ℕ)
    (hm : ∀ i k, k ≤ tries i (hist y σ ω N) → (∀ k' < k, ¬ shown (y i k' ω)) → ∑ k' ∈ Finset.range k, ℓ (y i k' ω) ≤ m) :
    ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ≤
      2 * Fintype.card I * (m + b) + 2 * (Finset.univ.filter fun i => ∃ k < N, shown (y i k ω)).card * (∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t + b) + 3 * b := by
  set K : ℝ≥0∞ := (Fintype.card I : ℝ≥0∞) with hK
  set F : ℝ≥0∞ := (((Finset.univ.filter fun i => ∃ k < N, shown (y i k ω)).card : ℕ) : ℝ≥0∞) with hF
  set L := ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t with hL
  set Z := hist y σ ω N with hZ
  have hKs : ∀ x : ℝ≥0∞, ∑ _i : I, x = K * x := fun x => by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  let open_ : List (I × O) → Prop := fun H => ∃ i, tries i H < tries i Z ∧ ¬ seen shown i H
  let A : List (I × O) → Prop := fun H => (∀ j, part ℓ shown false j H ≤ m + b) ∧ ∑ i, part ℓ shown true i H ≤ ∑ i, part ℓ shown false i H + b
  let B : List (I × O) → Prop := fun H => (∃ a : I → ℝ≥0∞, ∑ i, a i ≤ K * (m + b) + b ∧ ∀ j, part ℓ shown true j H ≤ a j + if seen shown j H then L + b else 0) ∧
    ∑ i, part ℓ shown false i H ≤ K * (m + b) + b + F * (L + b) + b
  have hAE : ∀ H, A H → ∑ i, part ℓ shown false i H ≤ K * (m + b) := fun H h => (Finset.sum_le_sum fun i _ => h.1 i).trans (hKs _).le
  have hAB : ∀ H, A H → B H := fun H h => ⟨⟨fun i => part ℓ shown true i H, h.2.trans (add_le_add (hAE H h) le_rfl), fun j => le_self_add⟩, (hAE H h).trans ((le_self_add.trans le_self_add).trans le_self_add)⟩
  have hBT : ∀ H, fits y ω H → H.length ≤ N → B H → ∑ i, part ℓ shown true i H ≤ K * (m + b) + b + F * (L + b) := by
    rintro H hH hHN ⟨⟨a, h1, h2⟩, -⟩
    calc _ ≤ ∑ i, (a i + if seen shown i H then L + b else 0) := Finset.sum_le_sum fun i _ => h2 i
      _ = ∑ i, a i + ∑ i, if seen shown i H then L + b else 0 := Finset.sum_add_distrib
      _ ≤ (K * (m + b) + b) + F * (L + b) := by
        refine add_le_add h1 ?_
        rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
        refine mul_le_mul_left ?_ _
        rw [hF]; exact_mod_cast Finset.card_le_card fun i hi => by
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
          obtain ⟨k, hk, h⟩ := (seen_tape i H hH).1 hi
          have h3 : tries i H ≤ H.length := by rw [← sum_tries]; exact Finset.single_le_sum (f := fun i => tries i H) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
          exact ⟨k, by omega, h⟩
  have key : ∀ t ≤ N, A (hist y R ω t) ∨ (¬ open_ (hist y R ω t) ∧ B (hist y R ω t)) := by
    intro t; induction t with
    | zero => intro _; exact Or.inl ⟨fun j => by simp [hist, part], by simp [hist, part]⟩
    | succ t ih =>
      intro ht
      have ih := ih (by omega)
      set H := hist y R ω t with hH
      have hfit : fits y ω H := fits_hist t
      set j := R H with hj
      set o := y j (tries j H) ω with ho
      have hs : hist y R ω (t + 1) = (j, o) :: H := rfl
      have hbo : ℓ o ≤ b := hb _ _
      rw [hs]
      -- how the two sums move
      have hother : ∀ a i, i ≠ j → part ℓ shown a i ((j, o) :: H) = part ℓ shown a i H := fun a i hi => by rw [part]; simp [Ne.symm hi]
      have hsame : ∀ a, (seen shown j H ↔ a = true) → ∀ i, part ℓ shown (!a) i ((j, o) :: H) = part ℓ shown (!a) i H := fun a ha i => by
        rw [part, ite_eq_right, add_zero]
        rintro ⟨h1, h2⟩; dsimp only at h1; subst h1; have := ha.symm.trans h2; cases a <;> simp at this
      have hself : ∀ a, (seen shown j H ↔ a = true) → part ℓ shown a j ((j, o) :: H) ≤ part ℓ shown a j H + b := fun a ha => by
        rw [part, ite_eq_left ⟨rfl, ha⟩]; exact add_le_add le_rfl hbo
      have hsum : ∀ a, (seen shown j H ↔ a = true) → ∑ i, part ℓ shown a i ((j, o) :: H) ≤ ∑ i, part ℓ shown a i H + b := fun a ha => by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), ← Finset.add_sum_erase _ (fun i => part ℓ shown a i H) (Finset.mem_univ j), Finset.sum_congr rfl fun i hi => hother a i (Finset.ne_of_mem_erase hi)]
        calc _ ≤ part ℓ shown a j H + b + ∑ i ∈ Finset.univ.erase j, part ℓ shown a i H := add_le_add (hself a ha) le_rfl
          _ = _ := by ring
      by_cases hop : open_ H
      · -- a skill of `σ` that has not shown its signal is still open
        have hA : A H := ih.resolve_right fun h => h.1 hop
        left
        obtain ⟨i, hi, hi'⟩ := hop
        by_cases hjs : seen shown j H
        · have ha : seen shown j H ↔ true = true := by simp [hjs]
          have h1 : ∀ i, part ℓ shown false i ((j, o) :: H) = part ℓ shown false i H := hsame true ha
          refine ⟨fun i => by rw [h1]; exact hA.1 i, ?_⟩
          simp only [h1]
          exact (hsum true ha).trans (add_le_add (hR.between H true ha ⟨i, by simpa using hi'⟩) le_rfl)
        · have ha : seen shown j H ↔ false = true := by simp [hjs]
          have h1 : ∀ i, part ℓ shown true i ((j, o) :: H) = part ℓ shown true i H := hsame false ha
          constructor
          · intro i'
            by_cases h2 : i' = j
            · subst h2
              refine (hself false ha).trans (add_le_add ?_ le_rfl)
              refine (hR.within H false ha i (by simpa using hi')).trans ?_
              have h3 : part ℓ shown false i H ≤ lost ℓ i H := by rw [← parts (shown := shown) i H]; exact le_self_add
              refine h3.trans ?_
              rw [lost_eq i H hfit]
              refine hm i _ hi.le fun k hk h4 => hi' ((seen_tape i H hfit).2 ⟨k, hk, h4⟩)
            · rw [hother _ _ h2]; exact hA.1 i'
          · simp only [h1]
            refine hA.2.trans (add_le_add (Finset.sum_le_sum fun i _ => ?_) le_rfl)
            rw [part]; exact le_self_add
      · have hB : B H := ih.elim (hAB H) fun h => h.2
        right
        have hmono : ∀ i, seen shown i H → seen shown i ((j, o) :: H) := fun i h => Or.inl h
        refine ⟨fun ⟨i, h1, h2⟩ => hop ⟨i, lt_of_le_of_lt (by rw [tries]; exact Nat.le_add_right _ _) h1, fun h => h2 (hmono i h)⟩, ?_⟩
        have hT := hBT H hfit (by rw [hH, hist_length]; omega) hB
        obtain ⟨⟨a, h1, h2⟩, h3⟩ := hB
        by_cases hjs : seen shown j H
        · have ha : seen shown j H ↔ true = true := by simp [hjs]
          have h4 : ∀ i, part ℓ shown false i ((j, o) :: H) = part ℓ shown false i H := hsame true ha
          refine ⟨⟨a, h1, fun i => ?_⟩, by simp only [h4]; exact h3⟩
          by_cases h5 : i = j
          · subst h5
            obtain ⟨i, hi⟩ := fewer_tries (H := H) (N := N) (by rw [hH, hist_length]; omega) σ ω (y := y)
            have h6 : seen shown i H := by by_contra h; exact hop ⟨i, hi, h⟩
            have h7 : part ℓ shown true j H ≤ L := by
              refine (hR.within H true ha i (by simpa using h6)).trans ?_
              have h8 : part ℓ shown true i H ≤ lost ℓ i H := by rw [← parts (shown := shown) i H]; exact le_add_self
              refine (h8.trans (lost_mono i hfit (fits_hist N) hi.le)).trans ?_
              rw [hL, ← lost_sum]
              exact Finset.single_le_sum (f := fun i => lost ℓ i (hist y σ ω N)) (fun _ _ => zero_le) (Finset.mem_univ i)
            rw [ite_eq_left (hmono _ hjs)]
            exact ((hself true ha).trans (add_le_add h7 le_rfl)).trans le_add_self
          · rw [hother _ _ h5]
            refine (h2 i).trans (add_le_add le_rfl ?_)
            by_cases h6 : seen shown i H
            · rw [ite_eq_left h6, ite_eq_left (hmono i h6)]
            · rw [ite_eq_right h6]; exact zero_le
        · have ha : seen shown j H ↔ false = true := by simp [hjs]
          have h4 : ∀ i, part ℓ shown true i ((j, o) :: H) = part ℓ shown true i H := hsame false ha
          refine ⟨⟨a, h1, fun i => ?_⟩, ?_⟩
          · rw [h4]
            refine (h2 i).trans (add_le_add le_rfl ?_)
            by_cases h6 : seen shown i H
            · rw [ite_eq_left h6, ite_eq_left (hmono i h6)]
            · rw [ite_eq_right h6]; exact zero_le
          · refine (hsum false ha).trans (add_le_add ?_ le_rfl)
            obtain ⟨i, hi⟩ := fewer_tries (H := H) (N := N) (by rw [hH, hist_length]; omega) σ ω (y := y)
            have h6 : seen shown i H := by by_contra h; exact hop ⟨i, hi, h⟩
            exact (hR.between H false ha ⟨i, by simpa using h6⟩).trans hT
  rw [← lost_sum]
  have hend : ∑ i, lost ℓ i (hist y R ω N) = ∑ i, part ℓ shown false i (hist y R ω N) + ∑ i, part ℓ shown true i (hist y R ω N) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => (parts i _).symm
  have hB : B (hist y R ω N) := (key N le_rfl).elim (hAB _) fun h => h.2
  rw [hend]
  calc _ ≤ (K * (m + b) + b + F * (L + b) + b) + (K * (m + b) + b + F * (L + b)) := add_le_add hB.2 (hBT _ (fits_hist N) (hist_length N).le hB)
    _ = _ := by ring

/-- **If signals mean nothing** the rule still loses at most `2 (K + F) (loss of σ + b) + 3 b`, so at most about four times the bound of the rule without signals. -/
theorem signals_safe (hR : TwoPiles ℓ shown R) {b : ℝ≥0∞} (hb : ∀ i k, ℓ (y i k ω) ≤ b) (σ : List (I × O) → I) (N : ℕ) :
    ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) R ω t ≤
      2 * ((Fintype.card I : ℝ≥0∞) + (((Finset.univ.filter fun i => ∃ k < N, shown (y i k ω)).card : ℕ) : ℝ≥0∞)) * (∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t + b) + 3 * b := by
  refine (signals hR hb σ N (m := ∑ t ∈ Finset.range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t) fun i k hk _ => ?_).trans (le_of_eq (by ring))
  calc _ ≤ ∑ k' ∈ Finset.range (tries i (hist y σ ω N)), ℓ (y i k' ω) := Finset.sum_le_sum_of_subset (Finset.range_mono hk)
    _ = lost ℓ i (hist y σ ω N) := (lost_eq i _ (fits_hist N)).symm
    _ ≤ _ := by rw [← lost_sum]; exact Finset.single_le_sum (f := fun i => lost ℓ i (hist y σ ω N)) (fun _ _ => zero_le) (Finset.mem_univ i)

end Shares

namespace Late
variable {I : Type*} [Fintype I]

/-- World `(A, g)`: every practice loses 1, but `g` is free from practice number `M` on. The skills in `A` show a signal from practice number `m` on. Outcome: signal, and whether the practice lost. -/
noncomputable def tape (m M : ℕ) (i : I) (k : ℕ) (ω : Finset I × Option I) : Bool × Bool := (decide (i ∈ ω.1 ∧ m ≤ k), !decide (ω.2 = some i ∧ M ≤ k))

/-- The loss that an outcome tells. -/
def pay (o : Bool × Bool) : ℕ := if o.2 then 1 else 0

variable {m M : ℕ} {R : List (I × Bool × Bool) → I}

omit [Fintype I] in
lemma same_run {ω ω' : Finset I × Option I} : ∀ {t : ℕ}, (∀ s < t, tape m M (R (hist (tape m M) R ω s)) (tries (R (hist (tape m M) R ω s)) (hist (tape m M) R ω s)) ω =
    tape m M (R (hist (tape m M) R ω s)) (tries (R (hist (tape m M) R ω s)) (hist (tape m M) R ω s)) ω') → hist (tape m M) R ω t = hist (tape m M) R ω' t
  | 0, _ => rfl
  | t + 1, h => by rw [hist, hist, ← same_run fun s hs => h s (hs.trans t.lt_succ_self), h t t.lt_succ_self]

omit [Fintype I] in
/-- Among the skills of `S` one is the last to come to `q` practices. -/
lemma last_one (c : I → ℕ → ℕ) (hc : ∀ i, Monotone (c i)) (q N : ℕ) {S : Finset I} (hS : S.Nonempty) : ∃ g ∈ S, ∀ t ≤ N, q ≤ c g t → ∀ i ∈ S, q ≤ c i t := by
  obtain ⟨g, hg, h⟩ := Finset.exists_max_image S (fun i => ((Finset.range (N + 1)).filter fun t => c i t < q).card) hS
  refine ⟨g, hg, fun t ht h1 i hi => ?_⟩
  by_contra h2
  have h3 : ((Finset.range (N + 1)).filter fun t => c g t < q).card ≤ t := by
    refine (Finset.card_le_card fun s hs => ?_).trans (Finset.card_range t).le
    simp only [Finset.mem_filter, Finset.mem_range] at hs ⊢
    by_contra h4; exact absurd (h1.trans (hc g (not_lt.1 h4))) (not_le.2 hs.2)
  have h4 : t + 1 ≤ ((Finset.range (N + 1)).filter fun t => c i t < q).card := by
    refine (Finset.card_range (t + 1)).symm.le.trans (Finset.card_le_card fun s hs => ?_)
    simp only [Finset.mem_filter, Finset.mem_range] at hs ⊢
    exact ⟨by omega, (hc i (by omega)).trans_lt (not_le.1 h2)⟩
  have := h i hi; omega

/-- The last `F` skills to come to `q` practices. -/
lemma last_ones (c : I → ℕ → ℕ) (hc : ∀ i, Monotone (c i)) (q N : ℕ) : ∀ F ≤ Fintype.card I, ∃ A : Finset I, A.card = F ∧ ∀ t ≤ N, ∀ a ∈ A, q ≤ c a t → ∀ i ∉ A, q ≤ c i t
  | 0, _ => ⟨∅, rfl, fun _ _ _ h => absurd h (Finset.notMem_empty _)⟩
  | F + 1, hF => by
    obtain ⟨A, hA, h⟩ := last_ones c hc q N F (by omega)
    have hne : (Aᶜ).Nonempty := by rw [← Finset.card_pos, Finset.card_compl]; omega
    obtain ⟨g, hg, h1⟩ := last_one c hc q N hne
    have hg' : g ∉ A := Finset.mem_compl.1 hg
    refine ⟨insert g A, by rw [Finset.card_insert_of_notMem hg', hA], fun t ht a ha h2 i hi => ?_⟩
    rw [Finset.mem_insert, not_or] at hi
    rcases Finset.mem_insert.1 ha with rfl | ha
    · exact h1 t ht h2 i (Finset.mem_compl.2 hi.2)
    · exact h t ht a ha h2 i hi.2

/-- **What signals can save, from below.** `F` of the `K` skills show a signal once they had `m` practices; one of these pays once it had `M`. Whatever rule `R` is used, for some such world it loses at least
`(K - F) m + F M`, or every one of its `N` episodes, though it knows `m`, `M` and `F`. The skill that pays, practised alone, loses at most `M`. With `F = K` signals say nothing: `K M`. -/
theorem signals_needed (R : List (I × Bool × Bool) → I) (hmM : m ≤ M) {F : ℕ} (hF : 0 < F) (hFK : F ≤ Fintype.card I) (N : ℕ) :
    ∃ (A : Finset I) (g : I), A.card = F ∧ g ∈ A ∧ min N ((Fintype.card I - F) * m + F * M) ≤ ∑ t ∈ Finset.range N, paid (tape m M) (fun i k ω => pay (tape m M i k ω)) R (A, some g) t ∧
      ∑ t ∈ Finset.range N, paid (tape m M) (fun i k ω => pay (tape m M i k ω)) (fun _ => g) (A, some g) t ≤ M := by
  obtain ⟨A, hA, h1⟩ := last_ones (fun i t => tries i (hist (tape m M) R (∅, none) t)) (fun i => tries_mono i) m N F hFK
  obtain ⟨g, hg, h2⟩ := last_one (fun i t => tries i (hist (tape m M) R (A, none) t)) (fun i => tries_mono i) M N (S := A) (by rw [← Finset.card_pos]; omega)
  refine ⟨A, g, hA, hg, ?_, ?_⟩
  · set h := hist (tape m M) R (A, some g) with hh
    -- how long every practice loses
    have hone : ∀ T ≤ N, (∀ s < T, tries g (h s) < M) → T ≤ ∑ t ∈ Finset.range N, paid (tape m M) (fun i k ω => pay (tape m M i k ω)) R (A, some g) t := by
      intro T hT hs
      refine le_trans ?_ (Finset.sum_le_sum_of_subset (Finset.range_mono hT))
      refine le_trans (by simp) (Finset.sum_le_sum (f := fun _ => 1) fun t ht => ?_)
      have := hs t (Finset.mem_range.1 ht)
      rw [paid]; simp only [pay]
      have h3 : ¬ (some g = some (R (h t)) ∧ M ≤ tries (R (h t)) (h t)) := by rintro ⟨h4, h5⟩; rw [← Option.some.inj h4] at h5; omega
      have h6 : (tape m M (R (h t)) (tries (R (h t)) (h t)) (A, some g)).2 = true := by simp only [tape, Bool.not_eq_true', decide_eq_false_iff_not]; exact h3
      rw [← hh]; exact (ite_eq_left h6).ge
    by_cases hex : ∃ t ≤ N, M ≤ tries g (h t)
    swap
    · push Not at hex
      exact (min_le_left _ _).trans (hone N le_rfl fun s hs => hex s hs.le)
    refine (min_le_right _ _).trans ?_
    have hf := Nat.find_spec hex
    set T := Nat.find hex with hT
    have hlt : ∀ s < T, tries g (h s) < M := fun s hs => by
      by_contra h3; exact Nat.find_min hex hs ⟨hs.le.trans hf.1, not_lt.1 h3⟩
    refine le_trans ?_ (hone T hf.1 hlt)
    have e1 : h T = hist (tape m M) R (A, none) T := same_run fun s hs => by
      have := hlt s hs
      simp only [tape, Prod.mk.injEq, true_and, Bool.not_inj_iff, decide_eq_decide]
      constructor
      · rintro ⟨h4, h5⟩; rw [← Option.some.inj h4] at h5; exact absurd h5 (not_le.2 this)
      · rintro ⟨h4, -⟩; exact absurd h4 (by simp)
    have hAM : ∀ i ∈ A, M ≤ tries i (h T) := by rw [e1] at hf ⊢; exact h2 T hf.1 hf.2
    -- before a skill of `A` has `m` practices nothing tells the world from the one without signals
    have hex' : ∃ t ≤ T, ∃ a ∈ A, m ≤ tries a (h t) := ⟨T, le_rfl, g, hg, hmM.trans hf.2⟩
    have hf' := Nat.find_spec hex'
    set T' := Nat.find hex' with hT'
    have hlt' : ∀ s < T', ∀ a ∈ A, tries a (h s) < m := fun s hs a ha => by
      by_contra h3; exact Nat.find_min hex' hs ⟨hs.le.trans hf'.1, a, ha, not_lt.1 h3⟩
    have e2 : h T' = hist (tape m M) R (∅, none) T' := same_run fun s hs => by
      have h3 := hlt' s hs
      have h4 := hlt s (hs.trans_le hf'.1)
      simp only [tape, Prod.mk.injEq, Bool.not_inj_iff, decide_eq_decide]
      constructor
      · constructor
        · rintro ⟨h5, h6⟩; exact absurd h6 (not_le.2 (h3 _ h5))
        · rintro ⟨h5, -⟩; exact absurd h5 (Finset.notMem_empty _)
      · constructor
        · rintro ⟨h5, h6⟩; rw [← Option.some.inj h5] at h6; exact absurd h6 (not_le.2 h4)
        · rintro ⟨h5, -⟩; exact absurd h5 (by simp)
    have hAm : ∀ i ∉ A, m ≤ tries i (h T) := by
      obtain ⟨h3, a, ha, h4⟩ := hf'
      intro i hi
      refine le_trans ?_ (tries_mono i h3)
      change m ≤ tries i (h T')
      rw [e2] at h4 ⊢; exact h1 T' (h3.trans hf.1) a ha h4 i hi
    calc _ = ∑ i ∈ Aᶜ, m + ∑ i ∈ A, M := by rw [Finset.sum_const, Finset.sum_const, Finset.card_compl, hA]; rfl
      _ ≤ ∑ i ∈ Aᶜ, tries i (h T) + ∑ i ∈ A, tries i (h T) := add_le_add (Finset.sum_le_sum fun i hi => hAm i (Finset.mem_compl.1 hi)) (Finset.sum_le_sum hAM)
      _ = ∑ i, tries i (h T) := Finset.sum_compl_add_sum A _
      _ = T := by rw [sum_tries, hh, hist_length]
  · have h3 : ∀ t, tries g (hist (tape m M) (fun _ => g) (A, some g) t) = t := fun t => by
      induction t with
      | zero => rfl
      | succ t ih => rw [tries_step, ih]; simp
    calc _ = ∑ t ∈ Finset.range N, if t < M then 1 else 0 := Finset.sum_congr rfl fun t _ => by
          rw [paid]; simp only [h3, pay, tape, true_and]; by_cases h4 : M ≤ t <;> simp [h4]
      _ = ((Finset.range N).filter fun t => t < M).card := by rw [Finset.card_filter]
      _ ≤ (Finset.range M).card := Finset.card_le_card fun t ht => by simp only [Finset.mem_filter, Finset.mem_range] at ht ⊢; exact ht.2
      _ = M := Finset.card_range M

end Late

end Practice
end Bamdp

#print axioms Bamdp.Practice.Process.rough_rollout
#print axioms Bamdp.Practice.Process.margin_rollout
#print axioms Bamdp.Practice.Process.ratio_rollout
#print axioms Bamdp.Practice.Process.no_margin
#print axioms Bamdp.Practice.Fooled.every_episode
#print axioms Bamdp.Practice.Fooled.start_charge
#print axioms Bamdp.Practice.Fallback.fallback_fails
#print axioms Bamdp.Practice.Shares.rule_exists
#print axioms Bamdp.Practice.Shares.shares
#print axioms Bamdp.Practice.Shares.against_member
#print axioms Bamdp.Practice.Shares.budget_run
#print axioms Bamdp.Practice.Shares.skill_budget
#print axioms Bamdp.Practice.Shares.least_lost
#print axioms Bamdp.Practice.Shares.least_lost_mean
#print axioms Bamdp.Practice.Shares.piles_exist
#print axioms Bamdp.Practice.Shares.signals
#print axioms Bamdp.Practice.Shares.signals_safe
#print axioms Bamdp.Practice.Late.signals_needed
