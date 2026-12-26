import BamdpPrice

/-!
# Least price when every episode lifts all skills

`kept_const` in `BamdpPrice` is about independent skills. Here all of them hang on shared parts that every episode trains, whatever is done in it: a loss in episode `t` is `g t` times
what the skill's own practice makes it, `g` never rising. `above σ t` is the expected loss of episode `t` before the lift, less that of the best practice in the world; what counts is
the sum of `g t * above σ t`.

* `lift_total`: least price as it is loses at most `G (1 + e)` times what any agent loses, if the lift takes at most a factor `G` off in the whole life.
* `least_breaks`: and that factor is real. One skill loses 1 at its first practice and nothing after it, another always loses `a`. Least price pays the 1 at once; an agent that waits
  one episode loses `g 0 * a + g 1`. The factor is `1 / (a + g 1 / g 0)`, with `a` as small as `2 / N`.
* `lift_known`: cut the life where `g` has halved, and in each phase follow least price for that phase alone. Then `4 (1 + e)`, however far `g` falls and however many skills.
* `lift_unknown`: phases of 1, 2, 4, … episodes need not know `g`: `m (1 + e)` in the first `2 ^ m - 1` episodes, for every `g` at once.

The proof adds one thing to `kept_const`: the loss of any agent in its first `T` episodes is no more than its loss up to the end of a phase that is `T` long, because every term is
at least 0. So nothing has to be carried over from phase to phase.

An added lift, `loss - g t`, is the same for all agents and leaves `above` as it is: `kept_const` holds unchanged (by hand; the losses must stay at least 0).

Computed (`benchmarks/bamdp_reference_v1/lift.py`, job 47267, known courses, `N` = 400, loss over the optimum). Three worlds, seven lifts: least price up to 33, phases by `g` up to 1.42, phases
1, 2, 4, … up to 5.0, the last where there is no lift at all and starting afresh is only waste.

What it does not say.
* `afresh` goes back to the start state of all skills at the start of a phase and forgets. Going on from what is saved should lose no more; that is not proved.
* The lift must come with every episode, lived or practised. If only practice lifts, waiting costs a practice, and an agent may choose how fast `g` falls: not covered.
* What is saved must be lifted with the rest. A state that is stored whole, shared parts included, keeps the loss it had.
* Whether the number of phases in `lift_unknown` is needed is open. Skills that help each other by different amounts are not covered; see `BamdpBuildShared`.
* No claim that anything here is new.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Lift
open Finset Price

/-! ### Phases -/

section Phases
variable {g e : ℕ → ℝ} {s : ℕ → ℕ} {l : ℕ → ℕ → ℝ} {c : ℝ}

lemma block (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) (hl : ∀ k u, 0 ≤ l k u) {k T : ℕ} (h : ∑ u ∈ range T, l k u ≤ c * ∑ u ∈ range T, e u) :
    ∑ u ∈ range T, g (s k + u) * l k u ≤ c * (g (s k) * ∑ u ∈ range T, e u) := by
  calc _ ≤ ∑ u ∈ range T, g (s k) * l k u := sum_le_sum fun u _ => mul_le_mul_of_nonneg_right (hg (Nat.le_add_right _ _)) (hl k u)
    _ = g (s k) * ∑ u ∈ range T, l k u := (mul_sum _ _ _).symm
    _ ≤ g (s k) * (c * ∑ u ∈ range T, e u) := mul_le_mul_of_nonneg_left h (g0 _)
    _ = _ := by ring

/-- Weights `g` fall by half from phase to phase and by no more within one. An agent that is within a factor `c` of `e` in each phase, counted from the first episode on, is within `4 c` by weight. -/
theorem halves (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) (e0 : ∀ t, 0 ≤ e t) (hl : ∀ k u, 0 ≤ l k u) (hc : 0 ≤ c) (h0 : s 0 = 0) (hs : Monotone s)
    (half : ∀ k, g (s (k + 1)) ≤ g (s k) / 2) (within : ∀ k t, s k ≤ t → t < s (k + 1) → g (s k) ≤ 2 * g t)
    (h : ∀ k, ∑ u ∈ range (s (k + 1) - s k), l k u ≤ c * ∑ u ∈ range (s (k + 1) - s k), e u) (m : ℕ) :
    ∑ k ∈ range m, ∑ u ∈ range (s (k + 1) - s k), g (s k + u) * l k u ≤ 4 * c * ∑ t ∈ range (s m), g t * e t := by
  have key : ∀ m, ∑ k ∈ range m, g (s k) * ∑ u ∈ range (s (k + 1) - s k), e u + 2 * g (s m) * ∑ t ∈ range (s m), e t ≤ 4 * ∑ t ∈ range (s m), g t * e t := fun m => by
    induction m with
    | zero => simp [h0]
    | succ m ih =>
      have h1 : ∑ u ∈ range (s (m + 1) - s m), e u ≤ ∑ t ∈ range (s (m + 1)), e t := sum_le_sum_of_subset_of_nonneg (range_mono (Nat.sub_le _ _)) fun t _ _ => e0 t
      have h2 : ∀ f : ℕ → ℝ, ∑ t ∈ range (s (m + 1)), f t = ∑ t ∈ range (s m), f t + ∑ t ∈ Ico (s m) (s (m + 1)), f t := fun f => (sum_range_add_sum_Ico f (hs (Nat.le_succ m))).symm
      have h3 : g (s m) * ∑ t ∈ Ico (s m) (s (m + 1)), e t ≤ 2 * ∑ t ∈ Ico (s m) (s (m + 1)), g t * e t := by
        rw [mul_sum, mul_sum]
        refine sum_le_sum fun t ht => ?_
        obtain ⟨h4, h5⟩ := mem_Ico.1 ht
        nlinarith [mul_le_mul_of_nonneg_right (within m t h4 h5) (e0 t)]
      have h6 : 0 ≤ ∑ t ∈ range (s (m + 1)), e t := sum_nonneg fun t _ => e0 t
      have h7 := mul_le_mul_of_nonneg_left h1 (g0 (s m))
      have h8 := mul_le_mul_of_nonneg_right (half m) h6
      rw [sum_range_succ, h2 fun t => g t * e t]
      rw [h2 e] at h7 h8 ⊢
      nlinarith
  have h1 := sum_le_sum fun k (_ : k ∈ range m) => block (s := s) hg g0 hl (h k)
  rw [← mul_sum] at h1
  have h2 : 0 ≤ 2 * g (s m) * ∑ t ∈ range (s m), e t := mul_nonneg (mul_nonneg two_pos.le (g0 _)) (sum_nonneg fun t _ => e0 t)
  nlinarith [mul_le_mul_of_nonneg_left (key m) hc, mul_nonneg hc h2]

/-- If no phase is longer than all that came before it and one more, the weights need not be known: the factor is `c` times the number of phases. -/
theorem doubles (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) (e0 : ∀ t, 0 ≤ e t) (hl : ∀ k u, 0 ≤ l k u) (hc : 0 ≤ c) (hs : Monotone s) (short : ∀ k, s (k + 1) - s k ≤ s k + 1)
    (h : ∀ k, ∑ u ∈ range (s (k + 1) - s k), l k u ≤ c * ∑ u ∈ range (s (k + 1) - s k), e u) (m : ℕ) :
    ∑ k ∈ range m, ∑ u ∈ range (s (k + 1) - s k), g (s k + u) * l k u ≤ m * c * ∑ t ∈ range (s m), g t * e t := by
  have h1 : ∀ k ∈ range m, ∑ u ∈ range (s (k + 1) - s k), g (s k + u) * l k u ≤ c * ∑ t ∈ range (s m), g t * e t := fun k hk => by
    refine (block (s := s) hg g0 hl (h k)).trans (mul_le_mul_of_nonneg_left ?_ hc)
    rw [mul_sum]
    calc _ ≤ ∑ t ∈ range (s (k + 1) - s k), g t * e t := sum_le_sum fun t ht => mul_le_mul_of_nonneg_right (hg (by have := mem_range.1 ht; have := short k; omega)) (e0 t)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (range_mono ((Nat.sub_le _ _).trans (hs (Nat.succ_le_of_lt (mem_range.1 hk))))) fun t _ _ => mul_nonneg (g0 t) (e0 t)
  have := sum_le_sum h1
  rw [sum_const, card_range, nsmul_eq_mul] at this
  linarith

/-- Weights that do not rise can be cut into such phases. -/
lemma phases {N : ℕ} (g0 : ∀ t < N, 0 < g t) (gN : ∀ t, N ≤ t → g t = 0) :
    ∃ s : ℕ → ℕ, s 0 = 0 ∧ Monotone s ∧ s N = N ∧ (∀ k, g (s (k + 1)) ≤ g (s k) / 2) ∧ ∀ k t, s k ≤ t → t < s (k + 1) → g (s k) ≤ 2 * g t := by
  have pos : ∀ t, 0 ≤ g t := fun t => by
    rcases lt_or_ge t N with h | h
    exacts [(g0 t h).le, (gN t h).ge]
  have ex : ∀ a, ∃ t, a ≤ t ∧ g t ≤ g a / 2 := fun a => ⟨max a N, le_max_left _ _, by rw [gN _ (le_max_right _ _)]; linarith [pos a]⟩
  set f : ℕ → ℕ := fun a => Nat.find (ex a) with hf
  set s : ℕ → ℕ := fun k => f^[k] 0 with hsd
  have hs1 : ∀ k, s (k + 1) = f (s k) := fun k => Function.iterate_succ_apply' f k 0
  have h1 : ∀ k, s k ≤ s (k + 1) ∧ g (s (k + 1)) ≤ g (s k) / 2 := fun k => by rw [hs1]; exact Nat.find_spec (ex (s k))
  have h2 : ∀ k, s k ≤ N := fun k => by
    induction k with
    | zero => exact Nat.zero_le _
    | succ k ih => rw [hs1]; exact Nat.find_min' (ex (s k)) ⟨ih, by rw [gN N le_rfl]; linarith [pos (s k)]⟩
  have h3 : ∀ k ≤ N, k ≤ s k := fun k => by
    induction k with
    | zero => intro _; exact Nat.zero_le _
    | succ k ih =>
      intro hk
      have h4 := ih (Nat.le_of_succ_le hk)
      rcases (h2 k).eq_or_lt with h | h
      · have := (h1 k).1; omega
      · have h5 := (h1 k).2
        have h6 : s k ≠ s (k + 1) := fun h7 => by rw [← h7] at h5; linarith [g0 _ h]
        have := (h1 k).1; omega
  refine ⟨s, rfl, monotone_nat_of_le_succ fun k => (h1 k).1, le_antisymm (h2 N) (h3 N le_rfl), fun k => (h1 k).2, fun k t ht ht' => ?_⟩
  rw [hs1] at ht'
  have := Nat.find_min (ex (s k)) ht'
  by_contra h5
  exact this ⟨ht, by linarith [not_le.1 h5]⟩

end Phases

/-! ### Skills with a common lift -/

section Lifted
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}
  {best : I → List O → ℝ} [MeasurableSingletonClass O] [Countable O]

variable (A best) in
/-- Expected loss above the best practice of the world in episode `t` of a life by `σ`. -/
noncomputable def above (σ : List ((I × Bool) × O) → I × Bool) (t : ℕ) : ℝ := loss A best σ t - ∫ ω, floor A ω ∂prior A

variable (A best) in
/-- `r T` is a rule for `T` episodes. The life is cut at `s 0, s 1, …`, and in each phase the rule for its length starts afresh. Every loss of episode `t` is `g t` times what the skill alone would lose. -/
noncomputable def afresh (g : ℕ → ℝ) (s : ℕ → ℕ) (r : ℕ → List ((I × Bool) × O) → I × Bool) (m : ℕ) : ℝ :=
  ∑ k ∈ range m, ∑ u ∈ range (s (k + 1) - s k), g (s k + u) * above A best (r (s (k + 1) - s k)) u

variable (hS : Saves A best) (hB : 0 ≤ B)
include hS hB

lemma phase_const {r : ℕ → List ((I × Bool) × O) → I × Bool} (hr : ∀ T : ℕ, 0 < T → Rule best (fun i => keptPrice (A i) (T / (T + 1)) (best i)) (r T)) (σ : List ((I × Bool) × O) → I × Bool) (T : ℕ) :
    ∑ u ∈ range T, above A best (r T) u ≤ (1 + Real.exp 1) * ∑ u ∈ range T, above A best σ u := by
  rcases Nat.eq_zero_or_pos T with rfl | hT
  · simp
  · exact kept_const_exp hS hB hT (hr T hT) σ

/-- **Least price as it is**, with one horizon and no thought of the lift: if the lift takes no more than a factor `G` off in the whole life, at most `G (1 + e)` times the loss of any agent. -/
theorem lift_total {N : ℕ} (hN : 0 < N) {g : ℕ → ℝ} (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) {G : ℝ} (hG : ∀ t < N, g 0 ≤ G * g t) {r : List ((I × Bool) × O) → I × Bool}
    (hr : Rule best (fun i => keptPrice (A i) (N / (N + 1)) (best i)) r) (σ : List ((I × Bool) × O) → I × Bool) :
    ∑ t ∈ range N, g t * above A best r t ≤ G * (1 + Real.exp 1) * ∑ t ∈ range N, g t * above A best σ t := by
  have : Nonempty I := ⟨(σ []).1⟩
  have ab : ∀ (τ : List ((I × Bool) × O) → I × Bool) t, 0 ≤ above A best τ t := fun τ t => sub_nonneg.2 (floor_le_loss hS hB τ t)
  have h1 : ∑ t ∈ range N, above A best r t ≤ (1 + Real.exp 1) * ∑ t ∈ range N, above A best σ t := kept_const_exp hS hB hN hr σ
  calc _ ≤ g 0 * ∑ t ∈ range N, above A best r t := by rw [mul_sum]; exact sum_le_sum fun t _ => mul_le_mul_of_nonneg_right (hg (Nat.zero_le t)) (ab r t)
    _ ≤ g 0 * ((1 + Real.exp 1) * ∑ t ∈ range N, above A best σ t) := mul_le_mul_of_nonneg_left h1 (g0 0)
    _ = (1 + Real.exp 1) * ∑ t ∈ range N, g 0 * above A best σ t := by rw [← mul_sum]; ring
    _ ≤ (1 + Real.exp 1) * ∑ t ∈ range N, G * (g t * above A best σ t) := mul_le_mul_of_nonneg_left (sum_le_sum fun t ht => by
        rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (hG t (mem_range.1 ht)) (ab σ t)) (by positivity)
    _ = _ := by rw [← mul_sum]; ring

/-- **A lift that all skills share, known beforehand.** Every episode, whatever is done in it, lifts all skills: a loss in episode `t` is `g t` times what the skill's own practice makes it, `g` positive and
never rising. Cut the life where `g` has halved and in each phase follow the least price for that phase alone. The loss is at most `4 (1 + e)` times that of any agent, however many skills and however far `g` falls. -/
theorem lift_known {N : ℕ} {g : ℕ → ℝ} (hg : Antitone g) (g0 : ∀ t, 0 < g t) : ∃ s : ℕ → ℕ, s 0 = 0 ∧ Monotone s ∧ s N = N ∧
    ∀ r : ℕ → List ((I × Bool) × O) → I × Bool, (∀ T : ℕ, 0 < T → Rule best (fun i => keptPrice (A i) (T / (T + 1)) (best i)) (r T)) → ∀ σ : List ((I × Bool) × O) → I × Bool,
      afresh A best g s r N ≤ 4 * (1 + Real.exp 1) * ∑ t ∈ range N, g t * above A best σ t := by
  set g' : ℕ → ℝ := fun t => if t < N then g t else 0 with hg'
  have g0' : ∀ t, 0 ≤ g' t := fun t => by simp only [hg']; split_ifs; exacts [(g0 t).le, le_rfl]
  have anti : Antitone g' := fun a b hab => by
    simp only [hg']; split_ifs with h1 h2
    exacts [hg hab, absurd (hab.trans_lt h1) h2, (g0 a).le, le_rfl]
  obtain ⟨s, h0, hs, hN, half, within⟩ := phases (N := N) (fun t ht => by change 0 < if t < N then g t else 0; rw [ite_eq_left ht]; exact g0 t) fun t ht => ite_eq_right (not_lt.2 ht)
  refine ⟨s, h0, hs, hN, fun r hr σ => ?_⟩
  have : Nonempty I := ⟨(σ []).1⟩
  have ab : ∀ (τ : List ((I × Bool) × O) → I × Bool) t, 0 ≤ above A best τ t := fun τ t => sub_nonneg.2 (floor_le_loss hS hB τ t)
  have h1 := halves (l := fun k u => above A best (r (s (k + 1) - s k)) u) anti g0' (ab σ) (fun k u => ab _ u) (by positivity) h0 hs half within (fun k => phase_const hS hB hr σ _) N
  rw [hN] at h1
  have e1 : ∑ t ∈ range N, g' t * above A best σ t = ∑ t ∈ range N, g t * above A best σ t := sum_congr rfl fun t ht => by simp only [hg', mem_range.1 ht, ite_true]
  have e2 : afresh A best g s r N = ∑ k ∈ range N, ∑ u ∈ range (s (k + 1) - s k), g' (s k + u) * above A best (r (s (k + 1) - s k)) u := by
    refine sum_congr rfl fun k hk => sum_congr rfl fun u hu => ?_
    have h2 : s k + u < N := by
      have := mem_range.1 hu
      have := hs (Nat.succ_le_of_lt (mem_range.1 hk)); simp only [Nat.succ_eq_add_one] at this; omega
    simp only [hg', h2, ite_true]
  rw [e2, ← e1]; exact h1

/-- **The same with a lift nobody knows.** Phases of `1, 2, 4, …` episodes, whatever `g` is: in the first `2 ^ m - 1` episodes the loss is at most `m (1 + e)` times that of any agent. -/
theorem lift_unknown {r : ℕ → List ((I × Bool) × O) → I × Bool} (hr : ∀ T : ℕ, 0 < T → Rule best (fun i => keptPrice (A i) (T / (T + 1)) (best i)) (r T)) (m : ℕ)
    {g : ℕ → ℝ} (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) (σ : List ((I × Bool) × O) → I × Bool) :
    afresh A best g (fun k => 2 ^ k - 1) r m ≤ m * (1 + Real.exp 1) * ∑ t ∈ range (2 ^ m - 1), g t * above A best σ t := by
  have : Nonempty I := ⟨(σ []).1⟩
  have ab : ∀ (τ : List ((I × Bool) × O) → I × Bool) t, 0 ≤ above A best τ t := fun τ t => sub_nonneg.2 (floor_le_loss hS hB τ t)
  exact doubles (s := fun k => 2 ^ k - 1) (l := fun k u => above A best (r (2 ^ (k + 1) - 1 - (2 ^ k - 1))) u) hg g0 (ab σ) (fun k u => ab _ u) (by positivity)
    (fun a b h => Nat.sub_le_sub_right (Nat.pow_le_pow_right two_pos h) 1) (fun k => by have := Nat.one_le_two_pow (n := k); simp only [pow_succ]; omega) (fun k => phase_const hS hB hr σ _) m

end Lifted

/-! ### Least price alone breaks: it is worth waiting for the lift -/

section Break

/-- A skill whose course is known: practice `k` loses `f k`. -/
noncomputable def known (f : ℕ → ℝ) (h : ∀ k, 0 ≤ f k ∧ f k ≤ 1) : Skill Unit Unit 1 where
  law := Measure.dirac ()
  prob := inferInstance
  out _ _ := ()
  loss k _ := f k
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg k _ := (h k).1
  loss_le k _ := (h k).2

/-- Two skills: `true` loses 1 at its first practice and nothing after it, `false` always loses `a`. -/
noncomputable def duel (a : ℝ) (ha : 0 ≤ a ∧ a ≤ 1) : Bool → Skill Unit Unit 1 := fun i =>
  if i then known (fun k => if k = 0 then 1 else 0) fun k => by split_ifs <;> norm_num else known (fun _ => a) fun _ => ha

lemma known_next (f : ℕ → ℝ) (hf : ∀ k, 0 ≤ f k ∧ f k ≤ 1) (β x : ℝ) (φ : List Unit → ℝ) (h : List Unit) : (known f hf).next β φ x h = f h.length - x + β * φ (() :: h) := by
  have hu : (known f hf).at_ h = Set.univ := by
    induction h with
    | nil => rfl
    | cons o h ih => rw [Skill.at_, ih, Set.univ_inter]; exact Set.eq_univ_of_forall fun _ => rfl
  have := (known f hf).prob
  exact Skill.avg_one (h := h) (by rw [hu]; simp) (f h.length - x + β * φ (() :: h))

lemma dear_next {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (β x : ℝ) (φ : List Unit → ℝ) (h : List Unit) : (duel a ha true).next β φ x h = (if h.length = 0 then 1 else 0) - x + β * φ (() :: h) :=
  known_next (fun k => if k = 0 then 1 else 0) (fun k => by split_ifs <;> norm_num) β x φ h
lemma steady_next {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (β x : ℝ) (φ : List Unit → ℝ) (h : List Unit) : (duel a ha false).next β φ x h = a - x + β * φ (() :: h) :=
  known_next (fun _ => a) (fun _ => ha) β x φ h

/-- **The least price alone has no factor.** Its first practice is the dear one, at the full weight `g 0`; an agent that waits one episode loses `g 0 * a + g 1`.
So the factor is at least `1 / (a + g 1 / g 0)`, whatever `N` is, as soon as `a > 2 / N`. -/
theorem least_breaks {N : ℕ} (hN : 2 ≤ N) {a : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (hNa : 2 / (N : ℝ) < a) :
    (∀ i k e, (duel a ha i).loss (k + 1) e ≤ (duel a ha i).loss k e) ∧
    ∃ σ, ∀ r, Rule (fun _ _ => 1) (fun i => keptPrice (duel a ha i) (N / (N + 1)) fun _ => 1) r → ∀ g : ℕ → ℝ, (∀ t, 0 ≤ g t) →
      g 0 ≤ ∑ t ∈ range N, g t * above (duel a ha) (fun _ _ => 1) r t ∧ ∑ t ∈ range N, g t * above (duel a ha) (fun _ _ => 1) σ t = g 0 * a + g 1 := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  obtain ⟨h0, h1, -⟩ := life_discount (by omega : 0 < N)
  set β : ℝ := N / (N + 1) with hβ
  set A := duel a ha with hA
  have hb : 0 < 1 - β := by linarith
  have hbest : ∀ h : List Unit, (0 : ℝ) ≤ 1 ∧ (1 : ℝ) ≤ 1 := fun _ => ⟨zero_le_one, le_rfl⟩
  have down : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e := by
    rintro (_ | _) k e
    · exact le_rfl
    · change (if k + 1 = 0 then (1 : ℝ) else 0) ≤ if k = 0 then 1 else 0
      rw [ite_eq_right (Nat.succ_ne_zero k)]; split_ifs <;> norm_num
  have hS : Saves A fun _ _ => (1 : ℝ) := harmless_saves zero_le_one down
  have hV := fun i => owe_plans (A := A i) h0 h1 zero_le_one hbest
  -- the floor is 0
  have hf : ∀ ω : Bool → Unit, floor A ω = 0 := fun ω => le_antisymm (floor_le ω true 1) (le_ciInf fun p => (A _).loss_nonneg _ _)
  have hab : ∀ σ t, above A (fun _ _ => 1) σ t = loss A (fun _ _ => 1) σ t := fun σ t => by simp only [above, hf, integral_zero, sub_zero]
  refine ⟨down, fun H => if H = [] then (false, true) else (true, true), fun r hr g hg => ⟨?_, ?_⟩⟩
  · -- the price of the dear skill is below `2 / N`
    have dear : keptPrice (A true) β (fun _ => 1) [] ≤ 2 / N := by
      refine csSup_le ⟨0, le_rfl, zero_le_one, saved_zero h0 h1 zero_le_one hbest (hV true) []⟩ fun x hx => ?_
      have later : ∀ n (h : List Unit), h ≠ [] → owe (A true) β (fun _ => 1) n x h ≤ -(x * geo β n) := fun n => by
        induction n with
        | zero => intro h _; simp only [geo, range_zero, sum_empty, mul_zero, neg_zero]; exact min_le_left _ _
        | succ n ih =>
          intro h hh
          refine (min_le_right _ _).trans ?_
          rw [hA, dear_next, ← hA, geo_succ]
          have h2 : h.length ≠ 0 := fun h2 => hh (List.length_eq_zero_iff.1 h2)
          simp only [h2, ite_false]
          nlinarith [mul_le_mul_of_nonneg_left (ih (() :: h) (by simp)) h0]
      have h2 := hx.2.2.ge.trans ((min_le_right _ _).trans (inf_le h0 h1 zero_le_one hbest (hV true) hx.1 hx.2.1 [] N))
      obtain ⟨n, hn⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
      have h3 : owe (A true) β (fun _ => 1) N x [] ≤ 1 - x * geo β N := by
        rw [hn]
        refine (min_le_right _ _).trans ?_
        rw [hA, dear_next, ← hA, geo_succ]
        simp only [List.length_nil, ite_true]
        nlinarith [mul_le_mul_of_nonneg_left (later n [()] (by simp)) h0]
      have h4 : (N : ℝ) / 2 ≤ geo β N := by
        have h5 : ∀ t : ℕ, 1 - (t : ℝ) / (N + 1) ≤ β ^ t := fun t => by
          have := one_add_mul_le_pow (a := β - 1) (by linarith) t
          rw [show 1 + (β - 1) = β by ring] at this
          refine le_trans (le_of_eq ?_) this
          rw [hβ]; field_simp; ring
        have h6 := sum_le_sum fun t (_ : t ∈ range N) => h5 t
        have h7 : ∀ n : ℕ, ∑ t ∈ range n, (1 - (t : ℝ) / (N + 1)) = n - n * (n - 1) / (2 * (N + 1)) := fun n => by
          induction n with
          | zero => simp
          | succ n ih => rw [sum_range_succ, ih]; push_cast; field_simp; ring
        rw [h7] at h6
        refine le_trans ?_ h6
        rw [le_sub_iff_add_le, ← le_sub_iff_add_le', div_le_iff₀ (by positivity)]
        nlinarith
      rw [le_div_iff₀ hN']
      nlinarith [mul_le_mul_of_nonneg_left h4 hx.1]
    -- the price of the steady one is `a`
    have cheap : a ≤ keptPrice (A false) β (fun _ => 1) [] := by
      have h2 : ∀ n h, 0 ≤ owe (A false) β (fun _ => 1) n a h := fun n => by
        have h3 : ∀ h : List Unit, 0 ≤ base β (fun _ => 1) a h := fun h => le_min le_rfl (div_nonneg (by linarith [ha.2]) hb.le)
        induction n with
        | zero => exact h3
        | succ n ih =>
          intro h
          refine le_min (h3 h) ?_
          rw [hA, steady_next, ← hA]
          simpa using mul_nonneg h0 (ih (() :: h))
      exact le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨ha.1, ha.2, le_antisymm (saved_nonpos h0 h1 zero_le_one hbest (hV false) a []) (le_min (h2 0 []) (le_ciInf fun n => h2 n []))⟩
    have first : (r []).1 = true := by
      by_contra h
      have h2 := hr.least [] true
      rw [Bool.eq_false_of_not_eq_true h] at h2
      exact absurd (cheap.trans (h2.trans dear)) (not_le.2 hNa)
    have h2 : loss A (fun _ _ => 1) r 0 = 1 := by
      have : ∀ ω, lost A (fun _ _ => 1) r ω 0 = 1 := fun ω => by
        change (if (r []).2 then (A (r []).1).loss (own (r []).1 []).length (ω (r []).1) else 1) = 1
        split_ifs
        · rw [first, show (own true ([] : List ((Bool × Bool) × Unit))).length = 0 by rw [own_length]; rfl]; change (if (0 : ℕ) = 0 then (1 : ℝ) else 0) = 1; simp
        · rfl
      simp only [loss, this, integral_const, probReal_univ, one_smul]
    have h3 : ∀ t ∈ range N, 0 ≤ g t * above A (fun _ _ => 1) r t := fun t _ => mul_nonneg (hg t) (sub_nonneg.2 (floor_le_loss hS zero_le_one r t))
    have h4 := single_le_sum h3 (mem_range.2 (by omega : 0 < N))
    rwa [hab, h2, mul_one] at h4
  · set σ : List ((Bool × Bool) × Unit) → Bool × Bool := fun H => if H = [] then (false, true) else (true, true) with hσ
    have own1 : ∀ ω t, (own true (hist (sees A) σ ω (t + 1))).length = t := fun ω t => by
      induction t with
      | zero => rw [own_length]; simp [hist, tries, hσ]
      | succ t ih =>
        rw [hist, show σ (hist (sees A) σ ω (t + 1)) = (true, true) by simp [hσ, hist], own_try, List.length_cons, ih]
    have h2 : ∀ t, loss A (fun _ _ => 1) σ t = if t = 0 then a else if t = 1 then 1 else 0 := fun t => by
      have : ∀ ω, lost A (fun _ _ => 1) σ ω t = if t = 0 then a else if t = 1 then 1 else 0 := fun ω => by
        cases t with
        | zero => rfl
        | succ t =>
          rw [lost, show σ (hist (sees A) σ ω (t + 1)) = (true, true) by simp [hσ, hist], cost]
          simp only [ite_true, own1]
          change (if t = 0 then (1 : ℝ) else 0) = _
          simp
      simp only [loss, this, integral_const, probReal_univ, one_smul]
    obtain ⟨n, rfl⟩ : ∃ n, N = n + 2 := ⟨N - 2, by omega⟩
    simp only [hab, h2]
    rw [sum_range_succ', sum_range_succ', sum_eq_zero fun t _ => by simp]
    simp; ring

end Break

end Lift
end Practice
end Bamdp

#print axioms Bamdp.Practice.Lift.halves
#print axioms Bamdp.Practice.Lift.doubles
#print axioms Bamdp.Practice.Lift.lift_total
#print axioms Bamdp.Practice.Lift.lift_known
#print axioms Bamdp.Practice.Lift.lift_unknown
#print axioms Bamdp.Practice.Lift.least_breaks
