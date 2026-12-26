import BamdpPricedEpisodes

/-!
# Live as if one went on so for a while and then lived by the mean, and choose anew each episode

The body in episodes and the exact normal belief of `PricedEpisodes`: moves known, pay `φ · v` and normal chance, a way held through an episode. No draws, no imagined worlds. Losses are in the mean over the belief at the start.

**In short.** A plan is a list of ways, an episode each, and then living by the mean to the end. `W` is what it loses at most: what each way gives away by the mean, and the certainty loss at what is known BY THEN. Live the first episode of the plan with the least `W`, then choose anew. The loss is no more than any plan on offer promised at the start. There is no `τ`, no `c`, and nothing has to be small. In a round body that is within 16 times of any agent and `shown`, from any belief that is even in the directions living doesn't show; in a chain of places within a constant with nothing beside (`chain_any`). Names not found here are in `review/untilwrong/UntilWrongKeepLiving.lean`.

**1. What is left of a plan is on offer tomorrow.**
* `best_of_agents`: living today as the best of a family of agents loses no more than each of them. Exact, for any body: corners, chance in the course, a mean that will show less, all of it is in the count. So the exact objective has no `F` at all.
* `keep_living`: the same with bounds `W` in closed form. `leak`: what tomorrow's bounds are above what today's promised. How nearly the least is found (`η`) is added once.
* `rolling`, `rolling_ok`: for ways about the mean (`Ways`, `plan`). The agent is there and a function of the record.
* The cost of a way by the mean does move with the mean. Counted from the mean (`mean + stray`) it doesn't. For a way that stands still, `held_costs`: its cost by the mean and the certainty loss together stay as they are.
* `mean_misses`: `(P + T)⁻¹` with the MEAN telling `T` promises too much where a course is by chance. `plan` goes over the courses.

**2. The price is the way's own.** One way, `j` episodes, sure telling (`held`, `plan_held`).
* The main form: price today's episode by every later fall, `G₀ = Σ_{t ≥ 1} P_t⁻¹ D P_t⁻¹ / 2` at what the plan will have told by then. A plan whose every episode is best by its own such price is best among all lists of ways (`list_price`). There is no `j` in it.
* `own_price`, for a `j` that is given (it doesn't find the best `j`: `held_too_long`): a way that is best by `j φ · m + φ · G* φ` is best for the life, `G* = Σ_t min(t, j) · (P_t)⁻¹ D (P_t)⁻¹ / 2` at its own `P_t`, however far the others lie. (`j` times the pay stands beside `G*`.) So one critic does it. What living shows is in `P_t`, so it comes off the price by itself.
* `best_by_own`: where ways can be mixed, the best is best by its own price. So there is such a way wherever there is a best one.
* `swaps_go_round`: swapping between two ways, each time by the price of the one held, can go round for ever though one is better. A mixture ends it. Taking the least of `W` never goes round.
* `asks_no_more`: never more is asked than living by the mean would lose.

**3. Against any agent.** The round body `limbs`: `2 d` acts anywhere, and keys that come anyhow. `n = 2 d N`, `p` what is known at the start, `J` the directions not shown.
* `limbs_loses`: the first episode by the belief as it is, `|J| · min (3/2 · Y √n, n / (2 p))`, and `shown`. Any mean, any `p`.
* `limbs_floor`: any agent loses `(|J| - 1) / 5 · min (Y √n, n / p)`.
* `from_any_belief`: the two, 16 apart, `|J| ≥ 2`. Two kinds of plan are enough there: the mean, or ONE episode of strays and then the mean.
* `rate_only`: a rate held to the end with no `j`, chosen anew each episode, is not enough: `√(a N log N)` against `2 √(a N)`.
* `hasty_right`: with `j` the cheap way beats the dear one. One episode alone wouldn't do there (450 against 455, by hand). So a way and a `j` are the fewest that serve in both.

**4. Corners.** `corner_asks`: with a corner counted by its bend, the plan itself asks until `(n / 6 a)^(2/3)` is known, whatever the mean. That agent does pay `N^(2/3)`. Counted exactly it doesn't, from a wide belief; see the numbers. By hand: at the worst width, `(a / N)^(1/3)`, any agent pays it.

**5. Where the best way will show less than today.** `rolling` counts only `T`, what living by the mean shows at EVERY mean; to count today's own is a `leak`. `falls`: promised less than 8, and then more than 62 whatever is asked. But it is more than 62 too had it been known at once, so the change itself costs about an episode's delay (by hand). Nothing general is proved.

**What it does not say.**
* In closed form a floor is still told from outside: `T` of the mean, and that a stray costs and tells the same about every mean. Only `best_of_agents` is free of it, and its count needs what an agent will do at each record to come.
* `G*` as ONE square is for sure telling. With chance in the course each course has its own price (by hand). If the chances hang on the way, nothing here says `W` is convex.
* 16 is for a belief even in the open directions. One open direction is left out: from a wide belief `v` itself shows it, `limbs_loses` still says `√n`, and the truth is by hand a log. `shown` is a log only where living shows enough: while `N f ≤ p` it goes with `N` (`shown_ge`). From a belief even in all directions it can be traded for a factor `17 + 15 κ (1 + log N)` (`within_a_log`). If living shows nothing (`J` all) it is nought.
* Nothing says how the least of `W` is found. A stray in many directions at once is one way here, as there are acts enough in an episode. If not, plans are lists of ways, or one critic must mix them.
* `corner_asks` and `rate_only` are for one number to learn. `rate_only` is a floor for that agent, not a rate that it meets.
* Pay is linear and its chance known; no discount.

**Numbers** (job 47941; `a = 1`; computed, not proved).

  | `N` | 100 | 1000 | 10⁴ | 10⁵ | 10⁶ |
  |---|---|---|---|---|---|
  | a rate alone, over one ask and then the mean | 1.69 | 2.03 | 2.33 | 2.58 | |
  | the same over `√log N` | .79 | .77 | .77 | .76 | |
  | corner `|v|`, belief of width 1, exact loss | 11 | 33 | 98 | 286 | 845 |
  | the same, by the bend | 15 | 62 | 268 | 1215 | 5505 |
  | corner, width `N^(-1/3)`, exact, over `N^(2/3)` | .63 | .63 | .63 | .63 | .63 |

The exact one grows as `N^0.47` from the wide belief, the bend as `N^0.66`.

From memory: this is rollout of a base policy (Bertsekas), and near to knowledge gradients (Frazier, Powell) and information-directed sampling (Russo, Van Roy).
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace KeepLiving
open Gaussian PricedEpisodes

/-! ### The best of a family, chosen anew each episode -/

section Keep
variable {k H U O I : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) {f g : (k → ℝ) → H → ℝ≥0∞} {top : (k → ℝ) → ℝ} {σ : ℕ → H → U}

/-- What is no more by every belief an episode may leave, is no more before it. -/
lemma onward_both (hY : 0 < Y) (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (hg : Measurable fun p : (k → ℝ) × H => g p.1 p.2) (u o) (l) : ∀ h,
    (∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o → ∫⁻ w, M.bel h' w * f w h' ≤ ∫⁻ w, M.bel h' w * g w h') → ∫⁻ w, M.bel h w * B.tell M f u o l w h ≤ ∫⁻ w, M.bel h w * B.tell M g u o l w h := by
  induction l with
  | zero => exact fun h hb => hb h (by simp [Body.told])
  | succ l ih =>
    intro h hb
    have hY2 : 0 < Y ^ 2 := by positivity
    simp only [Body.tell]
    rw [M.bayes hY (B.tell_at M hf u o l), M.bayes hY (B.tell_at M hg u o l)]
    exact lintegral_mono fun y => mul_le_mul_right (ih _ fun h' hh => hb h' (by
      rw [hh, M.C_nx, Belief.stepP_inv hY2 (M.pos h), Body.told_succ]; abel)) _

/-- What hangs on the coverage alone is known before the episode. -/
lemma tell_known (hY : 0 < Y) (u o) (l) : ∀ (w : k → ℝ) (h : H) (c : ℝ≥0∞), (∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o → g w h' = c) →
    B.tell M (fun w h => f w h + g w h) u o l w h = B.tell M f u o l w h + c := by
  induction l with
  | zero => intro w h c hc; simp only [Body.tell]; rw [hc h (by simp [Body.told])]
  | succ l ih =>
    intro w h c hc
    have hY2 : 0 < Y ^ 2 := by positivity
    have e : ∀ y, B.tell M (fun w h => f w h + g w h) u o l w (M.nx h (B.key l u o) y) = B.tell M f u o l w (M.nx h (B.key l u o) y) + c := fun y => ih _ _ _ fun h' hh => hc h' (by
      rw [hh, M.C_nx, Belief.stepP_inv hY2 (M.pos h), Body.told_succ]; abel)
    simp only [Body.tell, e, mul_add]
    rw [lintegral_add_right _ ((nrm_meas _).mul_const _), lintegral_mul_const _ (nrm_meas _)]
    simp only [nrm]; rw [nrm_all hY2, one_mul]

/-- What an episode loses in the mean. -/
noncomputable def lacks (top : (k → ℝ) → ℝ) (h : H) (u : U) : ℝ≥0∞ := ∫⁻ w, M.bel h w * ENNReal.ofReal (top w - B.pay w u)

/-- What comes after an episode, in the mean. -/
noncomputable def after (f : (k → ℝ) → H → ℝ≥0∞) (h : H) (u : U) : ℝ≥0∞ := ∑ o, ENNReal.ofReal (B.p u o) * ∫⁻ w, M.bel h w * B.tell M f u o L w h

lemma chances (u : U) : ∑ o, ENNReal.ofReal (B.p u o) = 1 := by
  rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => B.nn u o, B.one, ENNReal.ofReal_one]

lemma after_mono (hY : 0 < Y) (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (hg : Measurable fun p : (k → ℝ) × H => g p.1 p.2) (h u)
    (hfg : ∀ h', ∫⁻ w, M.bel h' w * f w h' ≤ ∫⁻ w, M.bel h' w * g w h') : after B M f h u ≤ after B M g h u :=
  sum_le_sum fun o _ => mul_le_mul_right (onward_both B M hY hf hg u o L h fun h' _ => hfg h') _

lemma after_const (hY : 0 < Y) (_hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (h u) (c : ℝ≥0∞) : after B M (fun w h => f w h + c) h u = after B M f h u + c := by
  have e : ∀ o, ∫⁻ w, M.bel h w * B.tell M (fun w h => f w h + c) u o L w h = (∫⁻ w, M.bel h w * B.tell M f u o L w h) + c := fun o => by
    simp only [B.tell_add M hY (fun _ => c), mul_add]
    rw [lintegral_add_right _ ((M.bel_meas h).mul_const _), lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
  simp only [after, e, mul_add, sum_add_distrib, ← sum_mul, chances, one_mul]

lemma lose_is (ht : Measurable top) (hσ : ∀ n, Measurable (σ n)) (n h) : ∫⁻ w, M.bel h w * B.lose M top σ (n + 1) w h = lacks B M top h (σ n h) + after B M (B.lose M top σ n) h (σ n h) := B.lose_mean M ht hσ n h

/-- **Nothing is lost beside any agent of a family, by living today as the one that is best from here on, and choosing anew tomorrow.** Any family, any body in episodes, corners or not; what each would lose is counted by the belief as it is. `η`: how far the choice may be from the best. -/
theorem best_of_agents (hY : 0 < Y) (ht : Measurable top) {π : I → ℕ → H → U} (hπ : ∀ i n, Measurable (π i n)) (hσ : ∀ n, Measurable (σ n)) {η : ℕ → ℝ≥0∞}
    (hs : ∀ n h, ∃ i, σ n h = π i n h ∧ ∀ i', ∫⁻ w, M.bel h w * B.lose M top (π i) (n + 1) w h ≤ (∫⁻ w, M.bel h w * B.lose M top (π i') (n + 1) w h) + η n) (n) :
    ∀ h i, ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ (∫⁻ w, M.bel h w * B.lose M top (π i) n w h) + ∑ m ∈ range n, η m := by
  induction n with
  | zero => intro h i; simp [Body.lose]
  | succ n ih =>
    intro h i'
    obtain ⟨i, e, hi⟩ := hs n h
    have mc : ∀ i, Measurable fun p : (k → ℝ) × H => B.lose M top (π i) n p.1 p.2 := fun i => B.lose_meas M ht (hπ i) n
    have h1 : after B M (B.lose M top σ n) h (σ n h) ≤ after B M (B.lose M top (π i) n) h (σ n h) + ∑ m ∈ range n, η m := by
      rw [← after_const B M hY (mc i)]
      refine after_mono B M hY (B.lose_meas M ht hσ n) ((mc i).add_const _) h _ fun h' => (ih h' i).trans (le_of_eq ?_)
      simp only [mul_add]
      rw [lintegral_add_right _ ((M.bel_meas h').mul_const _), lintegral_mul_const _ (M.bel_meas h'), M.bel_one, one_mul]
    rw [lose_is B M ht hσ, sum_range_succ]
    calc _ ≤ lacks B M top h (σ n h) + (after B M (B.lose M top (π i) n) h (σ n h) + ∑ m ∈ range n, η m) := add_le_add le_rfl h1
      _ = (∫⁻ w, M.bel h w * B.lose M top (π i) (n + 1) w h) + ∑ m ∈ range n, η m := by rw [lose_is B M ht (hπ i), e, add_assoc]
      _ ≤ _ := (add_le_add (hi i') le_rfl).trans (le_of_eq (by ring))

/-- **The same with what each plan would lose only bounded, `W`, in closed form.** All that is asked of `W`: a plan's bound covers its episode today and the bound of some plan on offer tomorrow. `leak`: by how much it doesn't. -/
theorem keep_living (hY : 0 < Y) (ht : Measurable top) {π : I → ℕ → H → U} (hσ : ∀ n, Measurable (σ n)) {W : I → ℕ → H → ℝ≥0∞} (hW : ∀ i n, Measurable (W i n)) {leak η : ℕ → ℝ≥0∞}
    (hc : ∀ i n, ∃ i', ∀ h, lacks B M top h (π i n h) + after B M (fun _ h' => W i' n h') h (π i n h) ≤ W i (n + 1) h + leak n)
    (hs : ∀ n h, ∃ i, σ n h = π i n h ∧ ∀ i', W i (n + 1) h ≤ W i' (n + 1) h + η n) (n) :
    ∀ h i, ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ W i n h + ∑ m ∈ range n, (leak m + η m) := by
  induction n with
  | zero => intro h i; simp [Body.lose]
  | succ n ih =>
    intro h i'
    obtain ⟨i, e, hi⟩ := hs n h
    obtain ⟨i₁, hc⟩ := hc i n
    have mc : Measurable fun p : (k → ℝ) × H => W i₁ n p.2 := (hW i₁ n).comp measurable_snd
    set c := ∑ m ∈ range n, (leak m + η m) with hcd
    have h1 : after B M (B.lose M top σ n) h (σ n h) ≤ after B M (fun _ h' => W i₁ n h') h (σ n h) + c := by
      rw [← after_const B M hY mc]
      refine after_mono B M hY (B.lose_meas M ht hσ n) (mc.add_const _) h _ fun h' => (ih h' i₁).trans (le_of_eq ?_)
      rw [lintegral_mul_const _ (M.bel_meas h'), M.bel_one, one_mul]
    rw [lose_is B M ht hσ, sum_range_succ]
    calc _ ≤ lacks B M top h (σ n h) + (after B M (fun _ h' => W i₁ n h') h (σ n h) + c) := add_le_add le_rfl h1
      _ ≤ W i (n + 1) h + leak n + c := by rw [← add_assoc, e]; exact add_le_add (hc h) le_rfl
      _ ≤ W i' (n + 1) h + η n + leak n + c := by gcongr; exact hi i'
      _ = _ := by ring

/-- A way held for good loses the same in every episode, in each world: what the best way by the mean gains in the mean is just what the certainty loss gives up. -/
theorem held_costs (hY : 0 < Y) (u : U) (n) : ∀ w h, B.lose M top (fun _ _ => u) n w h = n * ENNReal.ofReal (top w - B.pay w u) := by
  induction n with
  | zero => intro w h; simp [Body.lose]
  | succ n ih =>
    intro w h
    have e : ∀ o, B.tell M (B.lose M top (fun _ _ => u) n) u o L w h = n * ENNReal.ofReal (top w - B.pay w u) := fun o => by
      have z : ∀ (l : ℕ) (w : k → ℝ) (h : H), B.tell M (fun _ _ => 0) u o l w h = 0 := fun l => by
        induction l with
        | zero => exact fun _ _ => rfl
        | succ l ih => intro w h; simp [Body.tell, ih]
      have h1 := B.tell_add M hY (f := fun _ _ => 0) (fun w => n * ENNReal.ofReal (top w - B.pay w u)) u o L w h
      rw [z, zero_add] at h1
      rw [← h1]; congr 1; funext w h; rw [ih, zero_add]
    rw [Body.lose]
    simp only [e]
    rw [← sum_mul, chances, one_mul]
    push_cast; ring

/-- Such a choice can be made and be told from the record, in any family that can be counted. -/
theorem choice_ok {W : ℕ → ℕ → H → ℝ≥0∞} (hW : ∀ i n, Measurable (W i n)) {π : ℕ → ℕ → H → U} (hπ : ∀ i n, Measurable (π i n)) {η : ℕ → ℝ≥0∞} (hη : ∀ n, η n ≠ 0) :
    ∃ σ : ℕ → H → U, (∀ n, Measurable (σ n)) ∧ ∀ n h, ∃ i, σ n h = π i n h ∧ ∀ i', W i (n + 1) h ≤ W i' (n + 1) h + η n := by
  classical
  have ex : ∀ n h, ∃ i, W i (n + 1) h ≤ (⨅ i', W i' (n + 1) h) + η n := fun n h => by
    by_cases ht : (⨅ i', W i' (n + 1) h) = ⊤
    · exact ⟨0, by rw [ht]; simp⟩
    · obtain ⟨i, hi⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right ht (hη n)); exact ⟨i, hi.le⟩
  refine ⟨fun n h => π (Nat.find (ex n h)) n h, fun n => ?_, fun n h => ⟨_, rfl, fun i' => (Nat.find_spec (ex n h)).trans (add_le_add (iInf_le _ i') le_rfl)⟩⟩
  have mf : Measurable fun h => Nat.find (ex n h) := measurable_find (ex n) fun i => measurableSet_le (hW i _) ((Measurable.iInf fun i' => hW i' _).add_const _)
  exact LifeList.meas_at (fun i => hπ i n) fun j => mf (measurableSet_singleton j)
end Keep

/-! ### Plans about the mean, counted in closed form -/

section Plans
variable {k ι I H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- Ways about the mean: `way i h` costs no more than `e i` by the mean, goes the course `o` with chance `c i o`, and tells no less than `T i o` then, whatever the mean is. `top` bends by no more than `D = Σ g gᵀ`, but for `ε` an episode. -/
structure Ways (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (ε : ℝ) (way : I → H → U) (e : I → ℝ) (c : I → O → ℝ) (T : I → O → Matrix k k ℝ) : Prop where
  hY : 0 < Y
  hε : 0 ≤ ε
  mtop : Measurable top
  up : ∀ v u, B.pay v u ≤ top v
  bends : ∀ m, ∃ x, ∀ v, top v ≤ top m + x ⬝ᵥ (v - m) + ε + 1 / 2 * ∑ l, (g l ⬝ᵥ (v - m)) ^ 2
  mway : ∀ i, Measurable (way i)
  costs : ∀ i h, top (M.mean h) - B.pay (M.mean h) (way i h) ≤ e i
  chance : ∀ i h o, B.p (way i h) o = c i o
  hT : ∀ i o, (T i o).PosSemidef
  tells : ∀ i h o, Under (T i o) (B.told Y L (way i h) o)

/-- **What a plan loses at most**: the ways of the list one episode each, and then `i₀`, living by the mean, to the end. Each episode costs what its way gives away by the mean, and the certainty loss as it is by then. -/
noncomputable def plan (g : ι → k → ℝ) (ε : ℝ) (e : I → ℝ) (c : I → O → ℝ) (T : I → O → Matrix k k ℝ) (i₀ : I) : ℕ → List I → Matrix k k ℝ → ℝ
  | 0, _, _ => 0
  | n + 1, l, P => e (l.headD i₀) + ε + doubt g P + ∑ o, c (l.headD i₀) o * plan g ε e c T i₀ n l.tail (P + T (l.headD i₀) o)

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {ε : ℝ} {way : I → H → U} {e : I → ℝ} {c : I → O → ℝ} {T : I → O → Matrix k k ℝ} {i₀ : I} {σ : ℕ → H → U}

lemma Ways.nn (Q : Ways B M top g ε way e c T) (h : H) (i) : 0 ≤ e i ∧ ∀ o, 0 ≤ c i o :=
  ⟨by linarith [Q.costs i h, Q.up (M.mean h) (way i h)], fun o => by rw [← Q.chance i h]; exact B.nn _ _⟩

lemma plan_nonneg (Q : Ways B M top g ε way e c T) (h : H) (n) : ∀ l P, P.PosDef → 0 ≤ plan g ε e c T i₀ n l P := by
  induction n with
  | zero => exact fun _ _ _ => le_rfl
  | succ n ih =>
    intro l P hP
    have h1 := Q.nn h (l.headD i₀)
    exact add_nonneg (add_nonneg (add_nonneg h1.1 Q.hε) (doubt_nonneg hP)) (sum_nonneg fun o _ => mul_nonneg (h1.2 o) (ih _ _ (hP.add_posSemidef (Q.hT _ _))))

lemma plan_mono (Q : Ways B M top g ε way e c T) (h : H) (n) : ∀ l P P', P.PosDef → P'.PosDef → Under P P' → plan g ε e c T i₀ n l P' ≤ plan g ε e c T i₀ n l P := by
  induction n with
  | zero => exact fun _ _ _ _ _ _ => le_rfl
  | succ n ih =>
    intro l P P' hP hP' hu
    refine add_le_add (add_le_add le_rfl (doubt_mono hP hP' hu)) (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _ _ _ (hP.add_posSemidef (Q.hT _ _)) (hP'.add_posSemidef (Q.hT _ _)) fun y => ?_) ((Q.nn h _).2 o))
    simp only [add_mulVec, dotProduct_add]; linarith [hu y]

lemma plan_meas (n) : ∀ l, Measurable fun h => plan g ε e c T i₀ n l (M.C h)⁻¹ := by
  have key : ∀ n l, Measurable fun p : k → k → ℝ => plan g ε e c T i₀ n l (Matrix.of p) := fun n => by
    induction n with
    | zero => exact fun _ => measurable_const
    | succ n ih =>
      intro l
      simp only [plan]
      refine Measurable.add (measurable_const.add ?_) (Finset.measurable_sum _ fun o _ => ((ih l.tail).comp (?_ : Measurable fun p : k → k → ℝ => fun a b => p a b + T (l.headD i₀) o a b)).const_mul _)
      · have mi : Measurable fun p : k → k → ℝ => (Matrix.of p)⁻¹ := meas_inv (meas_matrix fun a b => by fun_prop)
        exact (Finset.measurable_sum _ fun l _ => meas_dot measurable_const (meas_mulVec mi measurable_const)).const_mul _
      · fun_prop
  exact fun l => (key n l).comp (by
    have mi : Measurable fun h => (M.C h)⁻¹ := meas_inv M.mC
    exact Measurable.of_eval fun a => Measurable.of_eval fun b => meas_entry mi a b)

/-- An episode by a way about the mean. -/
lemma lacks_le (Q : Ways B M top g ε way e c T) (i h) : lacks B M top h (way i h) ≤ ENNReal.ofReal (e i + ε + doubt g (M.C h)⁻¹) := by
  obtain ⟨x, hx⟩ := Q.bends (M.mean h)
  have h3 := M.squares Q.hY h (f := fun w => top w - B.pay w (way i h)) (x - B.keys (way i h)) g (a := e i + ε) (r := 1 / 2) (add_nonneg (Q.nn h i).1 Q.hε) (by norm_num) (fun w => sub_nonneg.2 (Q.up _ _)) fun w => by
    have h1 := hx w
    have h2 := Q.costs i h
    simp only [Body.pay, sub_dotProduct, dotProduct_sub] at h1 h2 ⊢
    linarith
  refine h3.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [PricedEpisodes.doubt, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)]

/-- **The agent that keeps living.** `S`: the plans on offer, any set of them where what is left of a plan is on offer too. It lives the first episode of the plan that loses least by `plan`, and chooses anew. It loses no more than ANY plan on offer promised at the start: nothing has to be small, or warm. -/
theorem rolling (Q : Ways B M top g ε way e c T) {S : Set (List I)} (hS : ∀ l ∈ S, l.tail ∈ S) (hσ : ∀ n, Measurable (σ n)) {η : ℕ → ℝ} (hη : ∀ n, 0 ≤ η n)
    (hs : ∀ n h, ∃ l ∈ S, σ n h = way (l.headD i₀) h ∧ ∀ l' ∈ S, plan g ε e c T i₀ (n + 1) l (M.C h)⁻¹ ≤ plan g ε e c T i₀ (n + 1) l' (M.C h)⁻¹ + η n) (n h) {l} (hl : l ∈ S) :
    ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ ENNReal.ofReal (plan g ε e c T i₀ n l (M.C h)⁻¹ + ∑ m ∈ range n, η m) := by
  have hc : ∀ (l : S) (n : ℕ), ∃ l' : S, ∀ h, lacks B M top h (way (l.1.headD i₀) h) + after B M (fun _ h' => ENNReal.ofReal (plan g ε e c T i₀ n l'.1 (M.C h')⁻¹)) h (way (l.1.headD i₀) h) ≤ ENNReal.ofReal (plan g ε e c T i₀ (n + 1) l.1 (M.C h)⁻¹) + 0 := fun l n => ⟨⟨l.1.tail, hS _ l.2⟩, fun h => by
    have hP := (M.pos h).inv
    set i := l.1.headD i₀ with hi
    have h4 := Q.nn h i
    have h6 : 0 ≤ PricedEpisodes.doubt g (M.C h)⁻¹ := PricedEpisodes.doubt_nonneg hP
    have h5 : ∀ o, 0 ≤ plan g ε e c T i₀ n l.1.tail ((M.C h)⁻¹ + T i o) := fun o => plan_nonneg Q h n _ _ (hP.add_posSemidef (Q.hT _ _))
    rw [add_zero, plan, ← hi, ENNReal.ofReal_add (add_nonneg (add_nonneg h4.1 Q.hε) h6) (sum_nonneg fun o _ => mul_nonneg (h4.2 o) (h5 o)), ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (h4.2 o) (h5 o)]
    refine add_le_add (lacks_le Q i h) (sum_le_sum fun o _ => ?_)
    rw [ENNReal.ofReal_mul (h4.2 o), Q.chance]
    refine mul_le_mul_right (B.onward M Q.hY ((plan_meas n _).ennreal_ofReal.comp measurable_snd) _ o L h fun h' e' => ?_) _
    rw [lintegral_mul_const _ (M.bel_meas h'), M.bel_one, one_mul, e']
    refine ENNReal.ofReal_le_ofReal (plan_mono Q h n _ _ _ (hP.add_posSemidef (Q.hT _ _)) (hP.add_posSemidef (told_psd B L _ _)) fun y => ?_)
    simp only [add_mulVec, dotProduct_add]; linarith [Q.tells i h o y]⟩
  have hs' : ∀ n h, ∃ l : S, σ n h = way (l.1.headD i₀) h ∧ ∀ l' : S, ENNReal.ofReal (plan g ε e c T i₀ (n + 1) l.1 (M.C h)⁻¹) ≤ ENNReal.ofReal (plan g ε e c T i₀ (n + 1) l'.1 (M.C h)⁻¹) + ENNReal.ofReal (η n) := fun n h => by
    obtain ⟨l, hl, h2, h3⟩ := hs n h
    exact ⟨⟨l, hl⟩, h2, fun l' => by
      rw [← ENNReal.ofReal_add (plan_nonneg Q h _ _ _ (M.pos h).inv) (hη n)]; exact ENNReal.ofReal_le_ofReal (h3 l'.1 l'.2)⟩
  have h1 := keep_living B M (I := S) (π := fun l _ => way (l.1.headD i₀)) (W := fun l n h => ENNReal.ofReal (plan g ε e c T i₀ n l.1 (M.C h)⁻¹)) (leak := fun _ => 0) (η := fun n => ENNReal.ofReal (η n)) Q.hY Q.mtop hσ (fun l n => (plan_meas n l.1).ennreal_ofReal) hc hs' n h ⟨l, hl⟩
  refine h1.trans (le_of_eq ?_)
  rw [ENNReal.ofReal_add (plan_nonneg Q h n _ _ (M.pos h).inv) (sum_nonneg fun m _ => hη m), ENNReal.ofReal_sum_of_nonneg fun m _ => hη m]
  simp

/-- Such an agent is there, and is a function of the record, for any plans that can be counted. -/
theorem rolling_ok [Countable I] (hw : ∀ i, Measurable (way i)) {S : Set (List I)} (h0 : [] ∈ S) (hp : ∀ n l h, 0 ≤ plan g ε e c T i₀ n l (M.C h)⁻¹) {η : ℕ → ℝ} (hη : ∀ n, 0 < η n) :
    ∃ σ : ℕ → H → U, (∀ n, Measurable (σ n)) ∧ ∀ n h, ∃ l ∈ S, σ n h = way (l.headD i₀) h ∧ ∀ l' ∈ S, plan g ε e c T i₀ (n + 1) l (M.C h)⁻¹ ≤ plan g ε e c T i₀ (n + 1) l' (M.C h)⁻¹ + η n := by
  have : Nonempty S := ⟨⟨[], h0⟩⟩
  obtain ⟨s, hs⟩ := exists_surjective_nat S
  obtain ⟨σ, m, h⟩ := choice_ok (W := fun i n h => ENNReal.ofReal (plan g ε e c T i₀ n (s i).1 (M.C h)⁻¹)) (π := fun i _ => way ((s i).1.headD i₀)) (η := fun n => ENNReal.ofReal (η n)) (fun i n => (plan_meas n _).ennreal_ofReal) (fun i _ => hw _) fun n => by simpa using hη n
  refine ⟨σ, m, fun n h' => ?_⟩
  obtain ⟨i, h1, h2⟩ := h n h'
  refine ⟨(s i).1, (s i).2, h1, fun l' hl => ?_⟩
  obtain ⟨i', hi⟩ := hs ⟨l', hl⟩
  have := h2 i'
  rw [hi, ← ENNReal.ofReal_add (hp _ _ _) (hη n).le] at this
  exact (ENNReal.ofReal_le_ofReal_iff (add_nonneg (hp _ _ _) (hη n).le)).1 this
end Plans

/-! ### One way held a while and then the mean, where an episode's telling is sure -/

section Held
variable {k ι I O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [Fintype O] {g : ι → k → ℝ} {ε e₀ e₁ : ℝ} {A A' P T T₀ T₁ F : Matrix k k ℝ}

/-- What is known after `t` episodes, `j` of them by a way that tells `T`, and by the mean after, which shows `F`. -/
noncomputable def known_by (T F P : Matrix k k ℝ) (j t : ℕ) : Matrix k k ℝ := P + ((min t j : ℕ) : ℝ) • T + ((t - j : ℕ) : ℝ) • F

/-- **`W`**: `j` of `n` episodes by a way that costs `e` by the mean and tells `T`, and then the mean. -/
noncomputable def held (g : ι → k → ℝ) (ε : ℝ) (F P : Matrix k k ℝ) (n j : ℕ) (e : ℝ) (T : Matrix k k ℝ) : ℝ :=
  ((min n j : ℕ) : ℝ) * e + n * ε + ∑ t ∈ range n, PricedEpisodes.doubt g (known_by T F P j t)

/-- It is the plan with one way in it. -/
theorem plan_held {e : I → ℝ} {c : I → O → ℝ} {T : I → Matrix k k ℝ} {i₀ : I} (h0 : e i₀ = 0) (h1 : ∀ i, ∑ o, c i o = 1) (i : I) (n) : ∀ j P,
    plan g ε e c (fun i _ => T i) i₀ n (List.replicate j i) P = held g ε (T i₀) P n j (e i) (T i) := by
  induction n with
  | zero => intro j P; simp [plan, held]
  | succ n ih =>
    intro j P
    rw [plan, ← sum_mul, h1, one_mul]
    cases j with
    | zero =>
      have := ih 0 (P + T i₀)
      simp only [List.replicate_zero] at this
      simp only [List.replicate_zero, List.headD_nil, List.tail_nil, this, held, sum_range_succ', h0]
      have e1 : ∀ t : ℕ, known_by (T i) (T i₀) P 0 (t + 1) = known_by (T i) (T i₀) (P + T i₀) 0 t := fun t => by
        simp only [known_by, Nat.min_zero, Nat.sub_zero]; push_cast; module
      have e2 : known_by (T i) (T i₀) P 0 0 = P := by simp [known_by]
      simp only [e1, e2, Nat.min_zero]; push_cast; ring
    | succ j =>
      simp only [List.replicate_succ, List.headD_cons, List.tail_cons, ih, held, sum_range_succ']
      have e1 : ∀ t : ℕ, known_by (T i) (T i₀) P (j + 1) (t + 1) = known_by (T i) (T i₀) (P + T i) j t := fun t => by
        simp only [known_by, Nat.add_min_add_right, Nat.add_sub_add_right]; push_cast; module
      have e2 : known_by (T i) (T i₀) P (j + 1) 0 = P := by simp [known_by]
      simp only [e1, e2, Nat.add_min_add_right]; push_cast; ring

/-- By how much a doubt falls with what is told, by first order: `A⁻¹ D A⁻¹ / 2`. -/
noncomputable def fall (g : ι → k → ℝ) (A : Matrix k k ℝ) : Matrix k k ℝ := (1 / 2 : ℝ) • ∑ l, vecMulVec (A⁻¹ *ᵥ g l) (A⁻¹ *ᵥ g l)

lemma fall_asks (A B : Matrix k k ℝ) : (fall g A * B).trace = 1 / 2 * ∑ l, (A⁻¹ *ᵥ g l) ⬝ᵥ B *ᵥ (A⁻¹ *ᵥ g l) := by
  rw [fall, smul_mul_assoc, trace_smul, Finset.sum_mul, trace_sum, smul_eq_mul]; simp only [trace_form]

/-- A doubt lies above its line, however far. -/
lemma above_line (hA : A.PosDef) (hA' : A'.PosDef) : PricedEpisodes.doubt g A - (fall g A * (A' - A)).trace ≤ PricedEpisodes.doubt g A' := by
  rw [fall_asks, PricedEpisodes.doubt, PricedEpisodes.doubt, ← mul_sub, ← sum_sub_distrib]
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => ?_) (by norm_num)
  have h1 := inv_form_ge hA' (g l) (A⁻¹ *ᵥ g l)
  have h2 := inv_form_eq hA (g l)
  rw [sub_mulVec, dotProduct_sub]; linarith

/-- **The price a way sets by itself**: all the falls that its telling meets, at what is known by then. One square form in the key. -/
noncomputable def own (g : ι → k → ℝ) (F P : Matrix k k ℝ) (n j : ℕ) (T : Matrix k k ℝ) : Matrix k k ℝ := ∑ t ∈ range n, ((min t j : ℕ) : ℝ) • fall g (known_by T F P j t)

lemma known_pos (hP : P.PosDef) (hT : T.PosSemidef) (hF : F.PosSemidef) (j t) : (known_by T F P j t).PosDef := (hP.add_posSemidef (hT.smul (by positivity))).add_posSemidef (hF.smul (by positivity))

lemma held_line (hP : P.PosDef) (hT₀ : T₀.PosSemidef) (hT₁ : T₁.PosSemidef) (hF : F.PosSemidef) (n j) (s : ℝ) :
    held g ε F P n j s T₀ - (own g F P n j T₀ * (T₁ - T₀)).trace ≤ held g ε F P n j s T₁ := by
  rw [own, Finset.sum_mul, trace_sum, held, held, add_sub_assoc, ← sum_sub_distrib]
  refine add_le_add le_rfl (sum_le_sum fun t _ => ?_)
  refine le_trans (le_of_eq ?_) (above_line (known_pos hP hT₀ hF j t) (known_pos hP hT₁ hF j t))
  have e : known_by T₁ F P j t - known_by T₀ F P j t = ((min t j : ℕ) : ℝ) • (T₁ - T₀) := by simp only [known_by]; module
  rw [e, smul_mul_assoc, mul_smul_comm]

/-- **A way that is best by its own price is best for the life.** Way `0` against way `1`, both held `j` episodes: if `0` is worth no less by the price that `0` itself sets, `0` loses no more. How far apart they lie doesn't matter, and there may be corners in the set of ways. So one critic does it, if the price and the way are right by each other. -/
theorem own_price (hP : P.PosDef) (hT₀ : T₀.PosSemidef) (hT₁ : T₁.PosSemidef) (hF : F.PosSemidef) (n j)
    (h : (own g F P n j T₁ * T₀).trace - ((min n j : ℕ) : ℝ) * e₀ ≤ (own g F P n j T₁ * T₁).trace - ((min n j : ℕ) : ℝ) * e₁) : held g ε F P n j e₁ T₁ ≤ held g ε F P n j e₀ T₀ := by
  have h1 := held_line (g := g) (ε := ε) hP hT₁ hT₀ hF n j e₀
  rw [mul_sub, trace_sub] at h1
  have e : held g ε F P n j e₀ T₁ = held g ε F P n j e₁ T₁ + ((min n j : ℕ) : ℝ) * (e₀ - e₁) := by simp only [held]; ring
  linarith

lemma inv_near (hA : A.PosDef) (B : Matrix k k ℝ) : ContinuousAt (fun θ : ℝ => (A + θ • B)⁻¹) 0 := by
  have c : Continuous fun θ : ℝ => A + θ • B := by fun_prop
  simp only [Matrix.inv_def, Ring.inverse_eq_inv']
  refine ContinuousAt.smul (ContinuousAt.inv₀ c.matrix_det.continuousAt ?_) c.matrix_adjugate.continuousAt
  simpa using hA.det_pos.ne'

/-- **And the other way round**: where ways can be mixed, the best way for the life is best by its own price. So there is such a way wherever there is a best one. -/
theorem best_by_own (hP : P.PosDef) (hT₀ : T₀.PosSemidef) (hT₁ : T₁.PosSemidef) (hF : F.PosSemidef) (n j)
    (h : ∀ θ : ℝ, 0 < θ → θ < 1 → held g ε F P n j e₀ T₀ ≤ held g ε F P n j (e₀ + θ * (e₁ - e₀)) (T₀ + θ • (T₁ - T₀))) :
    (own g F P n j T₀ * T₁).trace - ((min n j : ℕ) : ℝ) * e₁ ≤ (own g F P n j T₀ * T₀).trace - ((min n j : ℕ) : ℝ) * e₀ := by
  set D := T₁ - T₀ with hD
  have h1 : ∀ θ : ℝ, 0 < θ → θ < 1 → (own g F P n j (T₀ + θ • D) * D).trace ≤ ((min n j : ℕ) : ℝ) * (e₁ - e₀) := fun θ h0 h1 => by
    have p : (T₀ + θ • D).PosSemidef := by
      have := (hT₀.smul (by linarith : 0 ≤ 1 - θ)).add (hT₁.smul h0.le)
      rwa [show (1 - θ) • T₀ + θ • T₁ = T₀ + θ • D by rw [hD]; module] at this
    have h2 := held_line (g := g) (ε := ε) hP p hT₀ hF n j e₀
    have h3 := h θ h0 h1
    have e : held g ε F P n j (e₀ + θ * (e₁ - e₀)) (T₀ + θ • D) = held g ε F P n j e₀ (T₀ + θ • D) + θ * (((min n j : ℕ) : ℝ) * (e₁ - e₀)) := by simp only [held]; ring
    rw [show T₀ - (T₀ + θ • D) = -(θ • D) by module, mul_neg, trace_neg, mul_smul_comm, trace_smul, smul_eq_mul] at h2
    exact le_of_mul_le_mul_left (by linarith) h0
  have c : ContinuousAt (fun θ : ℝ => (own g F P n j (T₀ + θ • D) * D).trace) 0 := by
    simp only [own, Finset.sum_mul, trace_sum, smul_mul_assoc, trace_smul, fall_asks, smul_eq_mul]
    refine tendsto_finsetSum _ fun t _ => Filter.Tendsto.const_mul _ (Filter.Tendsto.const_mul _ (tendsto_finsetSum _ fun l _ => ?_))
    have i : ContinuousAt (fun θ : ℝ => (known_by (T₀ + θ • D) F P j t)⁻¹) 0 := by
      have := inv_near (known_pos hP hT₀ hF j t) (((min t j : ℕ) : ℝ) • D)
      refine this.congr (Filter.Eventually.of_forall fun θ => ?_)
      simp only [known_by]; congr 1; module
    have cont : Continuous fun X : Matrix k k ℝ => (X *ᵥ g l) ⬝ᵥ D *ᵥ (X *ᵥ g l) := by fun_prop
    exact cont.continuousAt.comp i
  have h2 : (own g F P n j T₀ * D).trace ≤ ((min n j : ℕ) : ℝ) * (e₁ - e₀) := by
    have := le_of_tendsto (c.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))) (by
      filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with θ hθ using h1 θ hθ.1 hθ.2)
    simpa using this
  rw [hD, mul_sub, trace_sub] at h2; linarith

/-- What is asked for is never more than what is at stake by living by the mean. -/
theorem asks_no_more {e : ℝ} (hP : P.PosDef) (hT : T.PosSemidef) (hF : F.PosSemidef) {n j : ℕ} (h : held g ε F P n j e T ≤ held g ε F P n 0 e T) :
    ((min n j : ℕ) : ℝ) * e ≤ ∑ t ∈ range n, PricedEpisodes.doubt g (P + (t : ℝ) • F) := by
  have h1 : 0 ≤ ∑ t ∈ range n, PricedEpisodes.doubt g (known_by T F P j t) := sum_nonneg fun t _ => PricedEpisodes.doubt_nonneg (known_pos hP hT hF j t)
  have h2 : ∀ t, known_by T F P 0 t = P + (t : ℝ) • F := fun t => by simp [known_by]
  simp only [held, h2, Nat.min_zero, Nat.cast_zero, zero_mul, zero_add] at h
  linarith
end Held

/-! ### One number to learn: what goes wrong, and what doesn't -/

section Scalar

/-- `hasty`, asked rightly. 1001 episodes, doubt `1 / (2 P)` from `P = 1`. The dear way costs 200 and tells 1, the cheap one costs .01 and tells .1. Every plan that begins with the dear one costs 200 at least; the cheap one for good, less than 35. -/
theorem hasty_right (j : ℕ) : ∑ i ∈ range 1001, (1 / 2 * (1 / (1 + (i : ℚ) / 10)) + 1 / 100) < ((min 1001 (j + 1) : ℕ) : ℚ) * 200 :=
  hasty.2.trans (by
    have : (1 : ℚ) ≤ ((min 1001 (j + 1) : ℕ) : ℚ) := by exact_mod_cast le_min (by norm_num) (by omega)
    linarith)

/-- **The mean telling isn't enough inside the inverse.** A way that tells 100 once in a hundred episodes, and else nothing: by the mean telling, 1, the doubt would halve. It falls by a hundredth. So `plan` goes over the courses. -/
theorem mean_misses : (1 : ℚ) / (1 + 1 / 100 * 100) = 1 / 2 ∧ (99 : ℚ) / 100 * (1 / 1) + 1 / 100 * (1 / (1 + 100)) > 99 / 100 := by norm_num

/-- What a rate `t` promises, asked for to the end at `a` a piece. -/
noncomputable def rate (a : ℝ) (n : ℕ) (P t : ℝ) : ℝ := n * (a * t) + ∑ m ∈ range n, 1 / (P + m * t)

lemma inv_sum_le {n : ℕ} (hn : 0 < n) : ∑ m ∈ range n, ((m : ℝ) + 1)⁻¹ ≤ 1 + Real.log n := by
  induction n, hn using Nat.le_induction with
  | base => simp
  | succ n hn ih =>
    have n0 : (0 : ℝ) < n := by exact_mod_cast hn
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < (n + 1) / n by positivity)
    rw [Real.log_div (by positivity) n0.ne'] at h1
    have h2 : 1 - ((n + 1) / (n : ℝ))⁻¹ = ((n : ℝ) + 1)⁻¹ := by field_simp; ring
    rw [sum_range_succ]; push_cast; linarith

/-- The best rate goes down as one over the root of the time left, but for a log. -/
lemma rate_small {a P t : ℝ} (ha : 0 < a) (hP : 0 < P) (ht : 0 ≤ t) {n : ℕ} (hn : 0 < n) (h : rate a n P t ≤ rate a n P (t / 2)) : t ^ 2 ≤ 2 * (1 + Real.log n) / (a * n) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ n by exact_mod_cast hn)
  rcases ht.eq_or_lt with rfl | ht
  · rw [zero_pow (by norm_num)]; positivity
  have h1 : ∑ m ∈ range n, (1 / (P + m * (t / 2)) - 1 / (P + m * t)) ≤ (1 + Real.log n) / t := by
    have h2 : ∑ m ∈ range n, (1 / (P + m * (t / 2)) - 1 / (P + m * t)) ≤ ∑ m ∈ range n, ((m : ℝ) + 1)⁻¹ / t := by
      obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
      rw [sum_range_succ', sum_range_succ]
      have : (0 : ℝ) ≤ ((n : ℝ) + 1)⁻¹ / t := by positivity
      have : ∑ m ∈ range n, (1 / (P + (m + 1 : ℕ) * (t / 2)) - 1 / (P + (m + 1 : ℕ) * t)) ≤ ∑ m ∈ range n, ((m : ℝ) + 1)⁻¹ / t := sum_le_sum fun m _ => by
        have m0 : (0 : ℝ) < (m : ℝ) + 1 := by positivity
        push_cast
        set x := ((m : ℝ) + 1) * t with hx
        have x0 : 0 < x := by positivity
        have e : ((m : ℝ) + 1)⁻¹ / t = 1 / x := by rw [hx]; field_simp
        have e2 : ((m : ℝ) + 1) * (t / 2) = x / 2 := by rw [hx]; ring
        rw [e, e2, div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) x0]
        nlinarith [mul_pos hP x0, mul_pos hP hP, mul_pos x0 x0]
      simp only [Nat.cast_zero, zero_mul, sub_self, add_zero]; linarith
    refine h2.trans ?_
    rw [← sum_div]
    refine div_le_div_of_nonneg_right ?_ ht.le
    exact inv_sum_le hn
  rw [sum_sub_distrib] at h1
  simp only [rate] at h
  have h3 : n * (a * t) / 2 ≤ (1 + Real.log n) / t := by linarith
  rw [le_div_iff₀ ht] at h3
  rw [le_div_iff₀ (by positivity)]; nlinarith

/-- **A rate alone, held to the end and chosen anew each episode, loses a root of a log**: `√(a N log N)` where a while and then the mean loses `2 √(a N)`. It asks for less than it should, as it means to ask for ever. `t i`: the rate best for the `N - i` episodes left, at what is known then. -/
theorem rate_only {a : ℝ} (ha : 0 < a) {N : ℕ} (hN : 2 ≤ N) {t P : ℕ → ℝ} (hP : 0 < P 0) (h0 : ∀ i, 0 ≤ t i) (h1 : ∀ i, P (i + 1) = P i + t i) (hb : ∀ i < N, ∀ s, 0 ≤ s → rate a (N - i) (P i) (t i) ≤ rate a (N - i) (P i) s) :
    let s := √(4 * (1 + Real.log N) / (a * N)); 1 / s * Real.log (1 + (N / 2 : ℕ) * s / P 0) ≤ ∑ i ∈ range N, (a * t i + 1 / P i) := by
  intro s
  have hN' : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast (by omega : 1 ≤ N))
  have s0 : 0 < s := Real.sqrt_pos.2 (by positivity)
  have p0 : ∀ i, 0 < P i := fun i => by induction i with
    | zero => exact hP
    | succ i ih => rw [h1]; linarith [h0 i]
  have small : ∀ i < N / 2, t i ≤ s := fun i hi => by
    refine Real.le_sqrt_of_sq_le ((rate_small ha (p0 i) (h0 i) (by omega : 0 < N - i) (hb i (by omega) _ (by linarith [h0 i]))).trans ?_)
    have h2 : (N : ℝ) ≤ 2 * ((N - i : ℕ) : ℝ) := by exact_mod_cast (by omega : N ≤ 2 * (N - i))
    have h3 : (0 : ℝ) < ((N - i : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < N - i)
    have h4 : Real.log ((N - i : ℕ) : ℝ) ≤ Real.log N := Real.log_le_log h3 (by exact_mod_cast Nat.sub_le _ _)
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    calc 2 * (1 + Real.log ((N - i : ℕ) : ℝ)) * (a * N) ≤ 2 * (1 + Real.log N) * (a * (2 * ((N - i : ℕ) : ℝ))) := by gcongr
      _ = _ := by ring
  have low : ∀ M ≤ N / 2, P M ≤ P 0 + M * s ∧ 1 / s * Real.log ((P 0 + M * s) / P 0) ≤ ∑ i ∈ range M, 1 / P i := fun M => by
    induction M with
    | zero => intro _; simp [hP.ne']
    | succ M ih =>
      intro hM
      obtain ⟨h2, h3⟩ := ih (by omega)
      refine ⟨by rw [h1]; push_cast; linarith [small M (by omega)], ?_⟩
      rw [sum_range_succ]
      set x := P 0 + M * s with hx
      have x0 : 0 < x := by positivity
      have e : P 0 + ((M + 1 : ℕ) : ℝ) * s = x + s := by rw [hx]; push_cast; ring
      have h4 : Real.log ((x + s) / P 0) = Real.log (x / P 0) + Real.log ((x + s) / x) := by
        rw [← Real.log_mul (by positivity) (by positivity)]; congr 1; field_simp
      have h5 : Real.log ((x + s) / x) ≤ s / x := (Real.log_le_sub_one_of_pos (by positivity)).trans (le_of_eq (by field_simp; ring))
      have h6 : 1 / x ≤ 1 / P M := one_div_le_one_div_of_le (p0 M) h2
      have h7 : 1 / s * Real.log ((x + s) / x) ≤ 1 / x := (mul_le_mul_of_nonneg_left h5 (by positivity)).trans (le_of_eq (by field_simp))
      rw [e, h4, mul_add]; linarith
  have h2 := (low (N / 2) le_rfl).2
  have e : (P 0 + (N / 2 : ℕ) * s) / P 0 = 1 + (N / 2 : ℕ) * s / P 0 := by field_simp
  rw [e] at h2
  refine h2.trans ((sum_le_sum fun i _ => ?_).trans (sum_le_sum_of_subset_of_nonneg (range_mono (Nat.div_le_self N 2)) fun i _ _ => ?_))
  · linarith [mul_nonneg ha.le (h0 i)]
  · have := p0 i; have := h0 i; positivity

/-- **With corners, counted by the bend of `corners_bend`, the plan itself is dear**: whatever the mean is, it asks until `n ≤ 6 a P^(3/2)` is known, so it does pay about `a^(1/3) n^(2/3)`. The best bend makes a doubt `1 / √P`; `a`: the price of a telling of one. -/
theorem corner_asks {a P t n : ℝ} (hP : 0 < P) (ht : 0 ≤ t) (h : ∀ s, 0 ≤ s → a * t + n / √(P + t) ≤ a * s + n / √(P + s)) : n ≤ 6 * a * √(P + t) ^ 3 := by
  set x := P + t with hx
  have x0 : 0 < x := by positivity
  have h1 := h (t + 3 * x) (by positivity)
  have e : √(P + (t + 3 * x)) = 2 * √x := by
    rw [show P + (t + 3 * x) = 2 ^ 2 * x by rw [hx]; ring, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  have r0 : 0 < √x := Real.sqrt_pos.2 x0
  rw [e] at h1
  have h2 : n / √x - n / (2 * √x) = n / (2 * √x) := by field_simp; ring
  have h3 : n / (2 * √x) ≤ 3 * a * x := by linarith
  rw [div_le_iff₀ (by positivity)] at h3
  calc n ≤ 3 * a * x * (2 * √x) := h3
    _ = 6 * a * √x ^ 3 := by nth_rewrite 1 [← Real.sq_sqrt x0.le]; ring

/-- **Where living will show less than it does.** `P = 1`, the mean shows 1 an episode today, a telling of one costs 1. Promised for 1000 episodes of doubt `1 / P`: less than 8. If the mean shows nothing from tomorrow on, no asking tomorrow keeps it under 62: the promise is broken by what it was worth. But had it been known today, 62 again: what the change itself costs is an episode's delay. -/
theorem falls : ∑ i ∈ range 1000, (1 : ℚ) / (1 + i) < 8 ∧ (∀ t : ℝ, 0 ≤ t → 62 < 1 + (t + 999 / (2 + t))) ∧ (∀ t : ℝ, 0 ≤ t → 62 < t + 1000 / (1 + t)) := by
  refine ⟨by decide +kernel, fun t ht => ?_, fun t ht => ?_⟩
  · have h : 1 + (t + 999 / (2 + t)) - 62 = ((t + 2 - 63 / 2) ^ 2 + 27 / 4) / (2 + t) := by field_simp; ring
    have : 0 < ((t + 2 - 63 / 2) ^ 2 + 27 / 4) / (2 + t) := by positivity
    linarith
  · have h : t + 1000 / (1 + t) - 62 = ((t + 1 - 63 / 2) ^ 2 + 31 / 4) / (1 + t) := by field_simp; ring
    have : 0 < ((t + 1 - 63 / 2) ^ 2 + 31 / 4) / (1 + t) := by positivity
    linarith

/-- **Swapping one way for another can go round for ever, where mixing them stops.** Two ways, `T = 0` for nothing and `T = 1` for .4; an episode after with doubt `1 / (1 + T)`. By the price of `0`, `1` is worth more; by the price of `1`, `0` is. `1` is the better of the two all the same. Of the mixtures, the one that is best by its own price, `(1 + T)² = 1 / .4`, is better than both. -/
theorem swaps_go_round : let J : ℝ → ℝ := fun T => 2 / 5 * T + 1 / (1 + T); let price : ℝ → ℝ := fun T => 1 / (1 + T) ^ 2
    (price 0 * 0 - 2 / 5 * 0 < price 0 * 1 - 2 / 5 * 1 ∧ price 1 * 1 - 2 / 5 * 1 < price 1 * 0 - 2 / 5 * 0) ∧ J 1 < J 0 ∧ ∀ T, 0 ≤ T → price T = 2 / 5 → (∀ s, 0 ≤ s → J T ≤ J s) ∧ J T < J 1 := by
  intro J price
  refine ⟨by norm_num [price], by norm_num [J], fun T hT h => ?_⟩
  have h2 : (1 + T) ^ 2 = 5 / 2 := by simp only [price] at h; field_simp at h; linarith
  have h3 : ∀ s, 0 ≤ s → J s - J T = 2 / 5 * (s - T) ^ 2 / (1 + s) := fun s hs => by
    simp only [J]; field_simp; nlinarith
  refine ⟨fun s hs => sub_nonneg.1 (by rw [h3 s hs]; positivity), sub_pos.1 ?_⟩
  rw [h3 1 zero_le_one]
  have : (1 - T) ≠ 0 := fun h => by have : T = 1 := by linarith
                                    rw [this] at h2; norm_num at h2
  positivity
end Scalar

/-! ### A round body with as many acts as there are sides -/

section Round
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y p f : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {J : Finset k}

/-- The keys of an episode: `q`, that come whatever is done, and then the acts. -/
noncomputable def limb (a : ℕ) (q : ℕ → k → ℝ) (l : ℕ) (u : k × Bool → k → ℝ) : k → ℝ :=
  if l < a then q l else if h : l - a < Fintype.card (k × Bool) then u ((Fintype.equivFin (k × Bool)).symm ⟨l - a, h⟩) else 0

lemma limb_sum {V : Type*} [AddCommMonoid V] (F : (k → ℝ) → V) (u) : ∑ l ∈ range (a + Fintype.card (k × Bool)), F (limb a q l u) = ∑ i ∈ range a, F (q i) + ∑ s, F (u s) := by
  rw [sum_range_add]
  congr 1
  · exact Finset.sum_congr rfl fun i hi => by rw [limb, ite_eq_left (mem_range.1 hi)]
  · rw [Finset.sum_range, ← Equiv.sum_comp (Fintype.equivFin (k × Bool)).symm]
    exact Finset.sum_congr rfl fun i _ => by
      have h : a + (i : ℕ) - a < Fintype.card (k × Bool) := by have := i.2; omega
      have e : (⟨a + (i : ℕ) - a, h⟩ : Fin (Fintype.card (k × Bool))) = i := Fin.ext (by simp)
      rw [limb, ite_eq_right (by omega), dite_eq_left h, e]

/-- **A round body.** Two acts an episode for each direction of `v`, that may be put anywhere, `x` paid `x · v - |x|² / 2` and chance; and `a` more with keys `q i` that come whatever is done. -/
noncomputable def limbs (a : ℕ) (q : ℕ → k → ℝ) : Body k (k × Bool → k → ℝ) Unit (a + Fintype.card (k × Bool)) where
  p _ _ := 1
  key l u _ := limb a q l u
  fare u := 1 / 2 * ∑ s, u s ⬝ᵥ u s
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey l _ := by
    unfold limb
    split_ifs
    · exact measurable_const
    · exact measurable_pi_apply _
    · exact measurable_const
  mfare := (Finset.measurable_sum _ fun s _ => meas_dot (measurable_pi_apply s) (measurable_pi_apply s)).const_mul _

/-- The best an episode can pay. -/
def crest (a : ℕ) (q : ℕ → k → ℝ) (v : k → ℝ) : ℝ := Fintype.card k * (v ⬝ᵥ v) + anyhow a q ⬝ᵥ v

lemma far_is (x v : k → ℝ) : ∑ j, (x j - v j) ^ 2 = x ⬝ᵥ x - 2 * (x ⬝ᵥ v) + v ⬝ᵥ v := by
  simp only [dotProduct, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by ring

lemma limbs_loss (v : k → ℝ) (u) : crest a q v - (limbs a q).pay v u = 1 / 2 * ∑ s, ∑ j, (u s j - v j) ^ 2 := by
  have e : (limbs a q).keys u = anyhow a q + ∑ s, u s := by
    simp only [Body.keys, univ_unique, sum_singleton, limbs, one_smul]; exact limb_sum id u
  have c : (Fintype.card (k × Bool) : ℝ) = 2 * Fintype.card k := by simp; ring
  rw [Body.pay, e, crest]
  simp only [limbs, add_dotProduct, far_is, sum_add_distrib, sum_sub_distrib, ← mul_sum, sum_const, card_univ, nsmul_eq_mul, c, sum_dotProduct]; ring

lemma limbs_told (u o) : (limbs a q).told Y (a + Fintype.card (k × Bool)) u o = told_anyhow Y a q + ∑ s, (Y ^ 2)⁻¹ • vecMulVec (u s) (u s) :=
  limb_sum (fun x => (Y ^ 2)⁻¹ • vecMulVec x x) u

/-- The bend of `crest`. -/
noncomputable def spokes (l : k) : k → ℝ := Pi.single l √(2 * Fintype.card k)

lemma spokes_sq (y : k → ℝ) : 1 / 2 * ∑ l, (spokes l ⬝ᵥ y) ^ 2 = Fintype.card k * (y ⬝ᵥ y) := by
  simp only [spokes, single_dotProduct, mul_pow, Real.sq_sqrt (show (0 : ℝ) ≤ 2 * Fintype.card k by positivity), ← mul_sum]
  simp only [dotProduct, ← sq]; ring

lemma spokes_doubt (P : Matrix k k ℝ) : PricedEpisodes.doubt spokes P = Fintype.card k * ∑ j, P⁻¹ j j := by
  have h : ∀ l, spokes l ⬝ᵥ P⁻¹ *ᵥ spokes l = 2 * Fintype.card k * P⁻¹ l l := fun l => by
    simp only [spokes, mulVec_single, dotProduct_smul, single_dotProduct, col_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    rw [mul_right_comm, Real.mul_self_sqrt (by positivity)]
  simp only [PricedEpisodes.doubt, h, ← mul_sum]; ring

/-- **The ways looked at**: in each direction one act to each side of the mean, by `E`. -/
def spread (M : Mind k H Y) (E : k → ℚ) (h : H) (s : k × Bool) : k → ℝ := M.mean h + Pi.single s.1 (if s.2 then (E s.1 : ℝ) else -E s.1)

noncomputable def spread_tells (Y : ℝ) (a : ℕ) (q : ℕ → k → ℝ) (E : k → ℚ) (_ : Unit) : Matrix k k ℝ := told_anyhow Y a q + diagonal fun j => 2 * (E j : ℝ) ^ 2 / Y ^ 2

lemma diag_form (x y : k → ℝ) : y ⬝ᵥ diagonal x *ᵥ y = ∑ j, x j * y j ^ 2 := by
  simp only [mulVec_diagonal, dotProduct]; exact Finset.sum_congr rfl fun j _ => by ring

lemma limbs_ways (M : Mind k H Y) (hY : 0 < Y) : Ways (limbs a q) M (crest a q) spokes 0 (spread M) (fun E => ∑ j, (E j : ℝ) ^ 2) (fun _ _ => 1) (spread_tells Y a q) where
  hY := hY
  hε := le_rfl
  mtop := ((meas_dot measurable_id measurable_id).const_mul _).add (meas_dot measurable_const measurable_id)
  up v u := by
    have : 0 ≤ crest a q v - (limbs a q).pay v u := by rw [limbs_loss]; positivity
    linarith
  bends m := ⟨(2 * Fintype.card k : ℝ) • m + anyhow a q, fun v => le_of_eq (by
    rw [spokes_sq]
    simp only [crest, add_dotProduct, dotProduct_sub, sub_dotProduct, smul_dotProduct, smul_eq_mul, dotProduct_comm v m]; ring)⟩
  mway E := Measurable.of_eval fun s => M.mmean.add_const _
  costs E h := le_of_eq (by
    have e : ∀ s : k × Bool, ∑ j, (spread M E h s j - M.mean h j) ^ 2 = (E s.1 : ℝ) ^ 2 := fun s => by
      simp only [spread, Pi.add_apply, add_sub_cancel_left, Pi.single_apply]
      rw [sum_eq_single s.1 (fun j _ h => by simp [h]) (by simp)]
      split_ifs <;> simp_all
    rw [limbs_loss]; simp only [e, Fintype.sum_prod_type, Fintype.sum_bool, sum_add_distrib]; ring)
  chance _ _ _ := rfl
  hT E o := anyhow_psd.add (PosSemidef.diagonal fun j => by positivity)
  tells E h o y := by
    rw [limbs_told]
    simp only [spread_tells, add_mulVec, dotProduct_add, diag_form, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, Fintype.sum_prod_type, Fintype.sum_bool]
    refine add_le_add le_rfl (sum_le_sum fun j _ => ?_)
    simp only [spread, add_dotProduct, single_dotProduct, ite_true, Bool.false_eq_true, ite_false, Rat.cast_neg]
    rw [show 2 * (E j : ℝ) ^ 2 / Y ^ 2 * y j ^ 2 = (Y ^ 2)⁻¹ * (2 * ((E j : ℝ) * y j) ^ 2) by field_simp, ← mul_add]
    exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (M.mean h ⬝ᵥ y)]) (by positivity)

/-- What the directions cost that living shows: a log. -/
noncomputable def shown (J : Finset k) (p f : ℝ) (N : ℕ) : ℝ := Fintype.card k * (Jᶜ.card * ∑ i ∈ range N, 1 / (p + i * f))

/-- The agent: it lives the mean, or strays from it for this one episode, whichever loses less by `plan`; and chooses anew. `η`: how nearly the least is found. -/
def Keeps (M : Mind k H Y) (a : ℕ) (q : ℕ → k → ℝ) (η : ℕ → ℝ) (σ : ℕ → H → k × Bool → k → ℝ) : Prop :=
  ∀ n h, ∃ l ∈ {l : List (k → ℚ) | l = [] ∨ ∃ E, l = [E]}, σ n h = spread M (l.headD 0) h ∧ ∀ l' ∈ {l : List (k → ℚ) | l = [] ∨ ∃ E, l = [E]},
    plan spokes 0 (fun E => ∑ j, (E j : ℝ) ^ 2) (fun _ _ => 1) (spread_tells Y a q) 0 (n + 1) l (M.C h)⁻¹ ≤ plan spokes 0 (fun E => ∑ j, (E j : ℝ) ^ 2) (fun _ _ => 1) (spread_tells Y a q) 0 (n + 1) l' (M.C h)⁻¹ + η n

theorem keeps_ok (M : Mind k H Y) (hY : 0 < Y) (a q) {η : ℕ → ℝ} (hη : ∀ n, 0 < η n) : ∃ σ, (∀ n, Measurable (σ n)) ∧ Keeps M a q η σ :=
  rolling_ok (S := {l : List (k → ℚ) | l = [] ∨ ∃ E, l = [E]}) (i₀ := 0) (limbs_ways (a := a) (q := q) M hY).mway (Or.inl rfl) (fun n _ h => plan_nonneg (limbs_ways M hY) h n _ _ (M.pos h).inv) hη

/-- One stray by `E` along `J`, today, and then the mean. -/
lemma stray_once (hY : 0 < Y) (hN : 0 < N) (hp : 0 < p) (hf : 0 ≤ f) {P : Matrix k k ℝ} (hP : P.PosDef) (h1 : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ P *ᵥ y)
    (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (E : ℚ) :
    plan spokes 0 (fun E => ∑ j, (E j : ℝ) ^ 2) (fun _ _ => 1) (spread_tells Y a q) 0 N [fun j => if j ∈ J then E else 0] P ≤
      Fintype.card k * ∑ j, P⁻¹ j j + J.card * ((E : ℝ) ^ 2 + N * Fintype.card k / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2)) + shown J p f N := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  set E' : k → ℚ := fun j => if j ∈ J then E else 0 with hE
  have h2 := plan_held (g := spokes) (ε := 0) (e := fun E : k → ℚ => ∑ j, (E j : ℝ) ^ 2) (c := fun _ (_ : Unit) => 1) (T := fun E => spread_tells Y a q E ()) (i₀ := 0) (by simp) (by simp) E' (n + 1) 1 P
  simp only [List.replicate_one] at h2
  have cost : ∑ j, (E' j : ℝ) ^ 2 = J.card * (E : ℝ) ^ 2 := by
    rw [← sum_subset (subset_univ J) fun j _ hj => by simp [hE, hj], ← nsmul_eq_mul, ← sum_const]
    exact Finset.sum_congr rfl fun j hj => by simp [hE, hj]
  have T0 : spread_tells Y a q 0 () = told_anyhow Y a q := by simp [spread_tells]
  have psd : (spread_tells Y a q E' ()).PosSemidef := anyhow_psd.add (PosSemidef.diagonal fun j => by positivity)
  have each : ∀ m : ℕ, PricedEpisodes.doubt spokes (known_by (spread_tells Y a q E' ()) (told_anyhow Y a q) P 1 (m + 1)) ≤ Fintype.card k * (J.card * (1 / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2)) + Jᶜ.card * (1 / (p + m * f))) := fun m => by
    have pos := known_pos hP psd (anyhow_psd (Y := Y) (a := a) (q := q)) 1 (m + 1)
    have form : ∀ y : k → ℝ, p * (y ⬝ᵥ y) + (∑ j, 2 * (E' j : ℝ) ^ 2 / Y ^ 2 * y j ^ 2) + m * (f * ∑ j ∈ Jᶜ, y j ^ 2) ≤ y ⬝ᵥ known_by (spread_tells Y a q E' ()) (told_anyhow Y a q) P 1 (m + 1) *ᵥ y := fun y => by
      have q0 : 0 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y := by have := (anyhow_psd (Y := Y) (a := a) (q := q)).dotProduct_mulVec_nonneg y; rwa [star_trivial] at this
      have m0 := mul_le_mul_of_nonneg_left (hs y) (Nat.cast_nonneg (α := ℝ) m)
      simp only [known_by, spread_tells, Nat.add_sub_cancel, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, diag_form, smul_eq_mul, show min (m + 1) 1 = 1 by omega, Nat.cast_one, one_mul]
      linarith [h1 y]
    have yy : ∀ (y : k → ℝ) j, y j ^ 2 ≤ y ⬝ᵥ y := fun y j => by
      simp only [dotProduct]; exact le_trans (le_of_eq (sq _)) (single_le_sum (f := fun l => y l * y l) (fun l _ => mul_self_nonneg _) (mem_univ j))
    rw [spokes_doubt]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [← sum_add_sum_compl J, ← nsmul_eq_mul, ← nsmul_eq_mul]
    refine add_le_add (sum_le_card_nsmul _ _ _ fun j hj => entry_le pos (by positivity) j fun y => ?_) (sum_le_card_nsmul _ _ _ fun j hj => entry_le pos (by positivity) j fun y => ?_)
    · refine le_trans ?_ (form y)
      have h3 : 2 * (E : ℝ) ^ 2 / Y ^ 2 * y j ^ 2 ≤ ∑ j, 2 * (E' j : ℝ) ^ 2 / Y ^ 2 * y j ^ 2 := le_trans (le_of_eq (by simp [hE, hj])) (single_le_sum (f := fun j => 2 * (E' j : ℝ) ^ 2 / Y ^ 2 * y j ^ 2) (fun _ _ => by positivity) (mem_univ j))
      have h4 := mul_le_mul_of_nonneg_left (yy y j) hp.le
      have h5 : 0 ≤ m * (f * ∑ j ∈ Jᶜ, y j ^ 2) := mul_nonneg (by positivity) (mul_nonneg hf (sum_nonneg fun _ _ => sq_nonneg _))
      rw [add_mul]; linarith
    · refine le_trans ?_ (form y)
      have h3 : y j ^ 2 ≤ ∑ j ∈ Jᶜ, y j ^ 2 := single_le_sum (f := fun j => y j ^ 2) (fun _ _ => sq_nonneg _) hj
      have h4 := mul_le_mul_of_nonneg_left (yy y j) hp.le
      have h5 := mul_le_mul_of_nonneg_left h3 (mul_nonneg (Nat.cast_nonneg (α := ℝ) m) hf)
      have h6 : 0 ≤ ∑ j, 2 * (E' j : ℝ) ^ 2 / Y ^ 2 * y j ^ 2 := sum_nonneg fun _ _ => by positivity
      rw [add_mul]; linarith
  rw [show spread_tells Y a q = (fun E (_ : Unit) => spread_tells Y a q E ()) from rfl, h2, held, sum_range_succ', T0, cost]
  have e0 : known_by (spread_tells Y a q E' ()) (told_anyhow Y a q) P 1 0 = P := by simp [known_by]
  have h3 := sum_le_sum fun m (_ : m ∈ range n) => each m
  rw [← mul_sum, sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum] at h3
  have h4 : ∑ i ∈ range n, 1 / (p + i * f) ≤ ∑ i ∈ range (n + 1), 1 / (p + i * f) := by
    rw [sum_range_succ]; have : 0 ≤ 1 / (p + n * f) := by positivity
    linarith
  have h5 : (n : ℝ) * (J.card * (1 / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2))) ≤ ((n + 1 : ℕ) : ℝ) * (J.card * (1 / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2))) := mul_le_mul_of_nonneg_right (by push_cast; linarith) (by positivity)
  have h6 := mul_le_mul_of_nonneg_left (add_le_add h5 (mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg (α := ℝ) Jᶜ.card))) (Nat.cast_nonneg (α := ℝ) (Fintype.card k))
  have e1 : (J.card : ℝ) * ((E : ℝ) ^ 2 + ((n + 1 : ℕ) : ℝ) * Fintype.card k / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2)) = J.card * (E : ℝ) ^ 2 + Fintype.card k * (((n + 1 : ℕ) : ℝ) * (J.card * (1 / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2)))) := by ring
  rw [e0, spokes_doubt, e1, shown, show min (n + 1) 1 = 1 by omega]
  push_cast at h3 h6 ⊢; linarith

/-- **What the agent loses, from any belief.** `n = 2 d N` acts; `p` is known in every direction at the least; `J`: the directions that living doesn't show, `f` what it shows of the others. An episode by the belief as it is, `|J|` times the lesser of `3 / 2 · Y √n` and `n / (2 p)`, and a log. -/
theorem limbs_loses (M : Mind k H Y) (hY : 0 < Y) (hN : 0 < N) (hd : 0 < Fintype.card k) (hp : 0 < p) (hf : 0 ≤ f) {η : ℕ → ℝ} (hη : ∀ n, 0 ≤ η n) {σ : ℕ → H → k × Bool → k → ℝ} (hσ : ∀ n, Measurable (σ n)) (hs : Keeps M a q η σ)
    (hq : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) {h : H} (h1 : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C h)⁻¹ *ᵥ y) :
    ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h ≤ ENNReal.ofReal (Fintype.card k * ∑ j, M.C h j j + J.card * min (3 / 2 * (Y * √(2 * Fintype.card k * N))) (2 * Fintype.card k * N / (2 * p)) + shown J p f N + ∑ m ∈ range N, η m) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hd' : (0 : ℝ) < Fintype.card k := by exact_mod_cast hd
  have hP := (M.pos h).inv
  have key : ∀ E : ℚ, ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h ≤ ENNReal.ofReal (Fintype.card k * ∑ j, M.C h j j + J.card * ((E : ℝ) ^ 2 + N * Fintype.card k / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2)) + shown J p f N + ∑ m ∈ range N, η m) := fun E => by
    have h2 := stray_once hY hN hp hf hP h1 hq E
    rw [nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)] at h2
    exact (rolling (limbs_ways M hY) (S := {l : List (k → ℚ) | l = [] ∨ ∃ E, l = [E]}) (by rintro l (rfl | ⟨E, rfl⟩) <;> exact Or.inl rfl) hσ hη hs N h (Or.inr ⟨_, rfl⟩)).trans (ENNReal.ofReal_le_ofReal (add_le_add h2 le_rfl))
  set n : ℝ := 2 * Fintype.card k * N with hn
  have n0 : 0 < n := by positivity
  have r0 : 0 < √n := Real.sqrt_pos.2 n0
  have rr : √n * √n = n := Real.mul_self_sqrt n0.le
  rcases le_total (3 / 2 * (Y * √n)) (n / (2 * p)) with hm | hm
  · rw [min_eq_left hm]
    set x := Y * √n / 2 with hx
    have x0 : 0 < x := by positivity
    obtain ⟨E, e1, e2⟩ := exists_rat_btwn (Real.sqrt_lt_sqrt x0.le (by linarith : x < 2 * x))
    have E0 : (0 : ℝ) < E := (Real.sqrt_pos.2 x0).trans e1
    have e3 : x ≤ (E : ℝ) ^ 2 := ((Real.sqrt_lt' E0).1 e1).le
    have e4 : (E : ℝ) ^ 2 ≤ 2 * x := ((Real.lt_sqrt E0.le).1 e2).le
    refine (key E).trans (ENNReal.ofReal_le_ofReal ?_)
    have e5 : N * Fintype.card k / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2) ≤ Y * √n / 2 := by
      have h3 : 2 * x / Y ^ 2 ≤ p + 2 * (E : ℝ) ^ 2 / Y ^ 2 := by
        have : 2 * x / Y ^ 2 ≤ 2 * (E : ℝ) ^ 2 / Y ^ 2 := by gcongr
        linarith
      refine (div_le_div_of_nonneg_left (by positivity) (by positivity) h3).trans (le_of_eq ?_)
      rw [hx]; field_simp; rw [sq, rr, hn]; ring
    have e6 : (E : ℝ) ^ 2 + N * Fintype.card k / (p + 2 * (E : ℝ) ^ 2 / Y ^ 2) ≤ 3 / 2 * (Y * √n) := by rw [hx] at e4; linarith
    have := mul_le_mul_of_nonneg_left e6 (Nat.cast_nonneg (α := ℝ) J.card)
    linarith
  · rw [min_eq_right hm]
    refine (key 0).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
    have : ((0 : ℚ) : ℝ) ^ 2 + N * Fintype.card k / (p + 2 * ((0 : ℚ) : ℝ) ^ 2 / Y ^ 2) = n / (2 * p) := by rw [hn]; simp; field_simp
    rw [this]
end Round

/-! ### What no agent gets below, from any belief that is even in the open directions -/

section Floor
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y p A : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {J : Finset k} {σ : ℕ → H → k × Bool → k → ℝ}

/-- The direction `j` of `J`, with what lies along `w` taken out. -/
noncomputable def beside (J : Finset k) (w : k → ℝ) (j : k) : k → ℝ := fun i => if i ∈ J then (if i = j then 1 else 0) - w j * w i / ∑ i ∈ J, w i ^ 2 else 0

lemma beside_dot (w y : k → ℝ) {j : k} (hj : j ∈ J) : beside J w j ⬝ᵥ y = y j - w j * ((∑ i ∈ J, w i * y i) / ∑ i ∈ J, w i ^ 2) := by
  have h1 : beside J w j ⬝ᵥ y = ∑ i ∈ J, ((if i = j then y i else 0) - w j * (w i * y i / ∑ i ∈ J, w i ^ 2)) := by
    simp only [dotProduct, beside, ite_mul, zero_mul, sum_ite_mem, univ_inter]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  rw [h1, sum_sub_distrib, ← mul_sum, sum_div, sum_ite_eq' J j, ite_eq_left hj]

lemma beside_self (w : k → ℝ) {j : k} (hj : j ∈ J) : beside J w j ⬝ᵥ w = 0 := by
  rw [beside_dot w w hj]
  simp only [← sq]
  by_cases h : ∑ i ∈ J, w i ^ 2 = 0
  · have := (sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (w i)).1 h j hj
    rw [pow_eq_zero_iff (by norm_num)] at this; simp [this]
  · rw [div_self h]; ring

lemma beside_sum (w z : k → ℝ) : ∑ j ∈ J, (beside J w j ⬝ᵥ z) ^ 2 ≤ ∑ j ∈ J, z j ^ 2 := by
  set c := (∑ i ∈ J, w i * z i) / ∑ i ∈ J, w i ^ 2 with hc
  have h1 : ∑ j ∈ J, (beside J w j ⬝ᵥ z) ^ 2 = ∑ j ∈ J, z j ^ 2 - 2 * c * ∑ i ∈ J, w i * z i + c ^ 2 * ∑ i ∈ J, w i ^ 2 := by
    rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact Finset.sum_congr rfl fun j hj => by rw [beside_dot w z hj]; ring
  by_cases h : ∑ i ∈ J, w i ^ 2 = 0
  · rw [h1, hc, h]; simp
  · have h2 : ∑ i ∈ J, w i * z i = c * ∑ i ∈ J, w i ^ 2 := by rw [hc]; field_simp
    have h3 : 0 ≤ c ^ 2 * ∑ i ∈ J, w i ^ 2 := mul_nonneg (sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _)
    rw [h1, h2]; linarith

lemma beside_norm (w : k → ℝ) {j : k} (hj : j ∈ J) : beside J w j ⬝ᵥ beside J w j = beside J w j j ∧ beside J w j j = 1 - w j ^ 2 / ∑ i ∈ J, w i ^ 2 := by
  have h1 : ∑ i ∈ J, w i * beside J w j i = 0 := by
    rw [← beside_self w hj, dotProduct, ← sum_subset (subset_univ J) fun i _ hi => by simp [beside, hi]]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  exact ⟨by rw [beside_dot w _ hj, h1]; simp, by simp [beside, hj]; ring⟩

lemma beside_trace (w : k → ℝ) : (J.card : ℝ) - 1 ≤ ∑ j ∈ J, beside J w j j := by
  rw [Finset.sum_congr rfl fun j hj => (beside_norm w hj).2, sum_sub_distrib, ← sum_div]
  have : (∑ i ∈ J, w i ^ 2) / ∑ i ∈ J, w i ^ 2 ≤ 1 := div_self_le_one _
  simp; linarith

/-- What is known in the open directions, but for the one of `w` itself. -/
noncomputable def beside_known (J : Finset k) (w : k → ℝ) (P : Matrix k k ℝ) : ℝ := ∑ j ∈ J, beside J w j ⬝ᵥ P *ᵥ beside J w j

lemma beside_meas (M : Mind k H Y) : Measurable fun p : (k → ℝ) × H => beside_known J p.1 (M.C p.2)⁻¹ := by
  have m1 : ∀ j, Measurable fun p : (k → ℝ) × H => beside J p.1 j := fun j => Measurable.of_eval fun i => by
    unfold beside
    split_ifs <;> fun_prop
  exact Finset.measurable_sum _ fun j _ => meas_dot (m1 j) (meas_mulVec (meas_inv (M.mC.comp measurable_snd)) (m1 j))

/-- The doubt that is there, whatever `w` is. -/
lemma doubt_low (M : Mind k H Y) (hA : 0 < A) (h : H) (w : k → ℝ) : 2 * ((J.card : ℝ) - 1) / A ≤ ∑ j, M.C h j j + beside_known J w (M.C h)⁻¹ / A ^ 2 := by
  have hC := M.pos h
  have hd := (Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit
  have low : ∀ j ∈ J, 2 * beside J w j j / A - beside J w j ⬝ᵥ (M.C h)⁻¹ *ᵥ beside J w j / A ^ 2 ≤ M.C h j j := fun j _ => by
    have h1 := inv_form_ge hC.inv (Pi.single j 1) ((1 / A) • beside J w j)
    rw [nonsing_inv_nonsing_inv _ hd] at h1
    simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, single_dotProduct, one_mul, mulVec_single_one, col_apply] at h1
    refine le_trans (le_of_eq ?_) h1; field_simp
  have h2 := sum_le_sum low
  have h3 : ∑ j ∈ J, M.C h j j ≤ ∑ j, M.C h j j := sum_le_sum_of_subset_of_nonneg (subset_univ J) fun j _ _ => by have := form_nonneg hC (Pi.single j 1); simpa using this
  rw [sum_sub_distrib, ← sum_div, ← sum_div, ← mul_sum] at h2
  have h4 : 2 * ((J.card : ℝ) - 1) / A ≤ 2 * (∑ j ∈ J, beside J w j j) / A := by have := beside_trace (J := J) w; gcongr
  rw [beside_known]; linarith

/-- An episode costs any agent the certainty loss at least. -/
lemma first_costs (M : Mind k H Y) (hY : 0 < Y) (h : H) (u) : ENNReal.ofReal (Fintype.card k * ∑ j, M.C h j j) ≤ lacks (limbs a q) M (crest a q) h u := by
  have c0 : ∀ j, 0 ≤ M.C h j j := fun j => by have := form_nonneg (M.pos h) (Pi.single j 1); simpa using this
  have one : ∀ (j : k) (b : ℝ), ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - b) ^ 2) = ENNReal.ofReal ((M.mean h j - b) ^ 2 + M.C h j j) := fun j b => by
    have := M.square hY h (Pi.single j 1) b; simpa using this
  have mq : ∀ (j : k) (b : ℝ), Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((w j - b) ^ 2) := fun j b => by
    have m1 : Measurable fun w : k → ℝ => (w j - b) ^ 2 := by fun_prop
    exact (M.bel_meas h).mul m1.ennreal_ofReal
  have e : ∀ w, M.bel h w * ENNReal.ofReal (crest a q w - (limbs a q).pay w u) = ENNReal.ofReal (1 / 2) * ∑ s, ∑ j, M.bel h w * ENNReal.ofReal ((w j - u s j) ^ 2) := fun w => by
    rw [limbs_loss, ENNReal.ofReal_mul (by norm_num), mul_left_comm, ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, mul_sum]
    refine congrArg _ (Finset.sum_congr rfl fun s _ => ?_)
    rw [ENNReal.ofReal_sum_of_nonneg fun j _ => sq_nonneg _, mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [show u s j - w j = -(w j - u s j) by ring, neg_sq]
  have m2 : ∀ s, Measurable fun w : k → ℝ => ∑ j, M.bel h w * ENNReal.ofReal ((w j - u s j) ^ 2) := fun s => Finset.measurable_sum _ fun j _ => mq j _
  rw [lacks]
  simp only [e]
  rw [lintegral_const_mul _ (Finset.measurable_sum _ fun s _ => m2 s), lintegral_finsetSum _ fun s _ => m2 s]
  simp only [lintegral_finsetSum _ fun j _ => mq j _, one]
  have h1 : ∀ s : k × Bool, ENNReal.ofReal (∑ j, M.C h j j) ≤ ∑ j, ENNReal.ofReal ((M.mean h j - u s j) ^ 2 + M.C h j j) := fun s => by
    rw [ENNReal.ofReal_sum_of_nonneg fun j _ => c0 j]
    exact sum_le_sum fun j _ => ENNReal.ofReal_le_ofReal (by linarith [sq_nonneg (M.mean h j - u s j)])
  refine le_trans (le_of_eq ?_) (mul_le_mul_right (sum_le_sum fun s _ => h1 s) _)
  rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => sum_nonneg fun j _ => c0 j, ← ENNReal.ofReal_mul (by norm_num)]
  congr 1
  have c : (Fintype.card (k × Bool) : ℝ) = 2 * Fintype.card k := by simp; ring
  rw [sum_const, card_univ, nsmul_eq_mul, c]; ring

/-- A life off the best place, against what it is told beside it: any agent, on its record. An act put AT `w` tells nothing beside `w`. -/
lemma owed (M : Mind k H Y) (hY : 0 < Y) (hA : 0 < A) (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hσ : ∀ n, Measurable (σ n)) (n) (hn : n ≤ N) : ∀ h,
    ENNReal.ofReal (n * (Fintype.card k * (2 * ((J.card : ℝ) - 1) / A))) ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal (1 + 2 * Fintype.card k * N / (Y ^ 2 * A ^ 2)) * (limbs a q).lose M (crest a q) σ n w h + ENNReal.ofReal (n * (Fintype.card k * (beside_known J w (M.C h)⁻¹ / A ^ 2)))) := by
  have mt : Measurable (crest a q) := (limbs_ways (a := a) (q := q) M hY).mtop
  induction n with
  | zero => intro h; simp
  | succ n ih =>
    intro h
    have hn' : (n : ℝ) ≤ N := by exact_mod_cast (by omega : n ≤ N)
    set d : ℝ := (Fintype.card k : ℝ) with hd
    have d0 : 0 ≤ d := by positivity
    set μ := ENNReal.ofReal (1 + 2 * d * N / (Y ^ 2 * A ^ 2)) with hμ
    set u := σ n h with hu
    set t : (k → ℝ) → ℝ := fun w => ∑ s, ∑ j ∈ J, (beside J w j ⬝ᵥ u s) ^ 2 with ht
    have t0 : ∀ w, 0 ≤ t w := fun w => sum_nonneg fun s _ => sum_nonneg fun j _ => sq_nonneg _
    have k0 : ∀ w, 0 ≤ beside_known J w (M.C h)⁻¹ := fun w => sum_nonneg fun j _ => form_nonneg (M.pos h).inv _
    set c : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal (n * (d * ((beside_known J w (M.C h)⁻¹ + t w / Y ^ 2) / A ^ 2))) with hc
    have ml := (limbs a q).lose_meas M mt hσ n
    have hk : ∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + (limbs a q).told Y (a + Fintype.card (k × Bool)) u () → ∀ w, beside_known J w (M.C h')⁻¹ = beside_known J w (M.C h)⁻¹ + t w / Y ^ 2 := fun h' e w => by
      have h0 : ∀ j ∈ J, ∀ i < a, q i ⬝ᵥ beside J w j = 0 := fun j _ i hi => by
        rw [dotProduct]
        refine Finset.sum_eq_zero fun l _ => ?_
        by_cases hl : l ∈ J
        · rw [hq i hi l hl, zero_mul]
        · simp [beside, hl]
      have ht' : t w = ∑ j ∈ J, ∑ s, (beside J w j ⬝ᵥ u s) ^ 2 := sum_comm
      rw [ht', beside_known, beside_known, e, limbs_told, sum_div, ← sum_add_distrib]
      refine Finset.sum_congr rfl fun j hj => ?_
      simp only [told_anyhow, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]
      rw [Finset.sum_eq_zero fun i hi => by rw [h0 j hj i (mem_range.1 hi)]; ring, zero_add, ← mul_sum, div_eq_inv_mul]
      simp only [dotProduct_comm (beside J w j)]
    have mκ := beside_meas (J := J) M
    have s1 : ENNReal.ofReal (n * (d * (2 * ((J.card : ℝ) - 1) / A))) ≤ ∫⁻ w, M.bel h w * (μ * (limbs a q).tell M ((limbs a q).lose M (crest a q) σ n) u () (a + Fintype.card (k × Bool)) w h + c w) := by
      have mG : Measurable fun p : (k → ℝ) × H => μ * (limbs a q).lose M (crest a q) σ n p.1 p.2 + ENNReal.ofReal (n * (d * (beside_known J p.1 (M.C p.2)⁻¹ / A ^ 2))) :=
        (ml.const_mul _).add (((mκ.div_const _).const_mul _).const_mul _).ennreal_ofReal
      have h1 := (limbs a q).onward_ge M hY (f := fun w h => μ * (limbs a q).lose M (crest a q) σ n w h + ENNReal.ofReal (n * (d * (beside_known J w (M.C h)⁻¹ / A ^ 2)))) mG u () (a + Fintype.card (k × Bool)) h fun h' _ => ih (by omega) h'
      refine h1.trans (le_of_eq (lintegral_congr fun w => ?_))
      rw [tell_known (limbs a q) M (f := fun w h => μ * (limbs a q).lose M (crest a q) σ n w h) (g := fun w h => ENNReal.ofReal (n * (d * (beside_known J w (M.C h)⁻¹ / A ^ 2)))) hY u () _ w h (c w) fun h' e => by simp only [hk h' e w, hc], (limbs a q).tell_mul M ml]
    have me : Measurable fun w : k → ℝ => crest a q w - (limbs a q).pay w u := mt.sub ((meas_dot measurable_const measurable_id).sub_const _)
    have mκ1 : Measurable fun w : k → ℝ => ENNReal.ofReal (d * (beside_known J w (M.C h)⁻¹ / A ^ 2)) := (((mκ.comp (measurable_id.prodMk measurable_const)).div_const _).const_mul _).ennreal_ofReal
    have s2 : ENNReal.ofReal (d * (2 * ((J.card : ℝ) - 1) / A)) ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal (crest a q w - (limbs a q).pay w u) + ENNReal.ofReal (d * (beside_known J w (M.C h)⁻¹ / A ^ 2))) := by
      have b := M.bel_meas h
      simp only [mul_add]
      have be : Measurable fun w => M.bel h w * ENNReal.ofReal (crest a q w - (limbs a q).pay w u) := b.mul me.ennreal_ofReal
      rw [lintegral_add_left be]
      refine le_trans ?_ (add_le_add (first_costs M hY h u) le_rfl)
      calc _ = ∫⁻ w, M.bel h w * ENNReal.ofReal (d * (2 * ((J.card : ℝ) - 1) / A)) := by rw [lintegral_mul_const _ b, M.bel_one, one_mul]
        _ ≤ ∫⁻ w, (M.bel h w * ENNReal.ofReal (d * ∑ j, M.C h j j) + M.bel h w * ENNReal.ofReal (d * (beside_known J w (M.C h)⁻¹ / A ^ 2))) := lintegral_mono fun w => by
          rw [← mul_add]
          refine mul_le_mul_right ((ENNReal.ofReal_le_ofReal ?_).trans ENNReal.ofReal_add_le) _
          rw [← mul_add]; exact mul_le_mul_of_nonneg_left (doubt_low M hA h w) d0
        _ = _ := by rw [lintegral_add_left (b.mul_const _), lintegral_mul_const _ b, M.bel_one, one_mul]
    have mB : Measurable fun w : k → ℝ => M.bel h w * (ENNReal.ofReal (crest a q w - (limbs a q).pay w u) + ENNReal.ofReal (d * (beside_known J w (M.C h)⁻¹ / A ^ 2))) := (M.bel_meas h).mul (me.ennreal_ofReal.add mκ1)
    have e : ((n + 1 : ℕ) : ℝ) * (d * (2 * ((J.card : ℝ) - 1) / A)) = n * (d * (2 * ((J.card : ℝ) - 1) / A)) + d * (2 * ((J.card : ℝ) - 1) / A) := by push_cast; ring
    rw [e]
    refine (ENNReal.ofReal_add_le.trans (add_le_add s1 s2)).trans ?_
    rw [← lintegral_add_right _ mB]
    refine lintegral_mono fun w => ?_
    rw [← mul_add]
    refine mul_le_mul_right ?_ _
    set l := crest a q w - (limbs a q).pay w u with hl
    have hl2 : l = 1 / 2 * ∑ s, ∑ j, (u s j - w j) ^ 2 := limbs_loss w u
    have l0 : 0 ≤ l := by rw [hl2]; positivity
    have hL : (limbs a q).lose M (crest a q) σ (n + 1) w h = ENNReal.ofReal l + (limbs a q).tell M ((limbs a q).lose M (crest a q) σ n) u () (a + Fintype.card (k × Bool)) w h := by
      rw [Body.lose]; simp [limbs, ← hu, hl]
    rw [hL, mul_add, add_right_comm (μ * ENNReal.ofReal _), add_comm (μ * (limbs a q).tell _ _ _ _ _ _ _) (c w), add_right_comm]
    refine add_le_add ?_ le_rfl
    have k1 := k0 w
    have t1 := t0 w
    rw [hμ, hc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add l0 (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have f1 : t w ≤ 2 * l := by
      rw [hl2, ht, ← mul_assoc]
      norm_num
      refine sum_le_sum fun s _ => ?_
      calc _ = ∑ j ∈ J, (beside J w j ⬝ᵥ (u s - w)) ^ 2 := Finset.sum_congr rfl fun j hj => by rw [dotProduct_sub, beside_self w hj, sub_zero]
        _ ≤ ∑ j ∈ J, (u s - w) j ^ 2 := beside_sum w _
        _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ J) fun j _ _ => sq_nonneg _
    set r := 1 / (Y ^ 2 * A ^ 2) with hr
    have r0 : 0 < r := by positivity
    have g1 : n * (d * ((beside_known J w (M.C h)⁻¹ + t w / Y ^ 2) / A ^ 2)) = n * (d * (beside_known J w (M.C h)⁻¹ / A ^ 2)) + n * (d * r) * t w := by rw [hr]; field_simp
    have g2 : 2 * d * N / (Y ^ 2 * A ^ 2) = 2 * (N * (d * r)) := by rw [hr]; ring
    have g3 : n * (d * r) * t w ≤ N * (d * r) * (2 * l) := by gcongr
    rw [g1, g2]; push_cast; linarith

/-- **No agent loses less than `(|J| - 1) / 5` times the lesser of `Y √n` and `n / p`**, `n = 2 d N`, from ANY belief that knows no more than `p` in the open directions `J`; whatever its mean is, and however wide it is. The one direction taken off is that of `v` itself: living at `v` shows it. -/
theorem limbs_floor (M : Mind k H Y) (hY : 0 < Y) (hN : 0 < N) (hd : 0 < Fintype.card k) (hp : 0 < p) (hJ : 2 ≤ J.card) (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hσ : ∀ n, Measurable (σ n)) {h : H}
    (hk : ∀ y : k → ℝ, (∀ j ∉ J, y j = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ p * (y ⬝ᵥ y)) :
    ENNReal.ofReal (((J.card : ℝ) - 1) / 5 * min (Y * √(2 * Fintype.card k * N)) (2 * Fintype.card k * N / p)) ≤ ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hd' : (0 : ℝ) < Fintype.card k := by exact_mod_cast hd
  have hJ' : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  set n : ℝ := 2 * Fintype.card k * N with hn
  have n0 : 0 < n := by positivity
  have r0 : 0 < √n := Real.sqrt_pos.2 n0
  have rr : √n * √n = n := Real.mul_self_sqrt n0.le
  set m := max (√n / Y) p with hm
  have m0 : 0 < m := lt_max_of_lt_right hp
  have mp : p ≤ m := le_max_right _ _
  have mr : √n / Y ≤ m := le_max_left _ _
  have h1 := owed (N := N) (σ := σ) M hY (show 0 < 2 * m by positivity) hq hσ N le_rfl h
  rw [← hn] at h1
  set V := ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h with hV
  have b := M.bel_meas h
  have ml : Measurable fun w => M.bel h w * (limbs a q).lose M (crest a q) σ N w h := b.mul (((limbs a q).lose_meas M (limbs_ways M hY).mtop hσ N).comp (measurable_id.prodMk measurable_const))
  have hK : ∀ w, beside_known J w (M.C h)⁻¹ ≤ p * J.card := fun w => by
    rw [beside_known, mul_comm, ← nsmul_eq_mul]
    refine sum_le_card_nsmul _ _ _ fun j hj => (hk _ fun i hi => by simp [beside, hi]).trans ?_
    obtain ⟨e1, e2⟩ := beside_norm (J := J) w hj
    rw [e1, e2]
    have : 0 ≤ w j ^ 2 / ∑ i ∈ J, w i ^ 2 := div_nonneg (sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _)
    nlinarith
  have hμ : 1 + n / (Y ^ 2 * (2 * m) ^ 2) ≤ 5 / 4 := by
    have h2 : √n ≤ m * Y := (div_le_iff₀ hY).1 mr
    have h3 : n ≤ (m * Y) ^ 2 := by rw [← rr, ← sq]; exact pow_le_pow_left₀ r0.le h2 2
    have h4 : n / (Y ^ 2 * (2 * m) ^ 2) ≤ 1 / 4 := by rw [div_le_iff₀ (by positivity)]; nlinarith
    linarith
  set z := n * ((J.card : ℝ) - 1) / (4 * m) with hz
  have z0 : 0 ≤ z := div_nonneg (mul_nonneg n0.le (by linarith)) (by positivity)
  have h2 : ENNReal.ofReal (2 * z) ≤ ENNReal.ofReal (5 / 4) * V + ENNReal.ofReal z := by
    have e1 : N * (Fintype.card k * (2 * ((J.card : ℝ) - 1) / (2 * m))) = 2 * z := by rw [hz, hn]; field_simp; ring
    rw [e1] at h1
    refine h1.trans ?_
    calc _ ≤ ∫⁻ w, (ENNReal.ofReal (5 / 4) * (M.bel h w * (limbs a q).lose M (crest a q) σ N w h) + M.bel h w * ENNReal.ofReal z) := lintegral_mono fun w => by
          rw [mul_add, mul_left_comm]
          refine add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal hμ) _) (mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _)
          calc _ ≤ N * (Fintype.card k * (p * J.card / (2 * m) ^ 2)) := by have := hK w; gcongr
            _ ≤ N * (Fintype.card k * (m * (2 * ((J.card : ℝ) - 1)) / (2 * m) ^ 2)) := by gcongr; linarith
            _ = z := by rw [hz, hn]; field_simp; ring
      _ = _ := by rw [lintegral_add_left (ml.const_mul _), lintegral_const_mul _ ml, lintegral_mul_const _ b, M.bel_one, one_mul]
  have h3 : ENNReal.ofReal z ≤ ENNReal.ofReal (5 / 4) * V := by
    rw [two_mul, ENNReal.ofReal_add z0 z0] at h2
    exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h2
  have h4 : z = 5 / 4 * (((J.card : ℝ) - 1) / 5 * (n / m)) := by rw [hz]; field_simp
  rw [h4, ENNReal.ofReal_mul (by norm_num)] at h3
  refine le_trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ (by linarith))) ((ENNReal.mul_le_mul_iff_right (by simp) ENNReal.ofReal_ne_top).1 h3)
  rcases le_total (√n / Y) p with h5 | h5
  · rw [hm, max_eq_right h5]; exact min_le_right _ _
  · rw [hm, max_eq_left h5]
    refine (min_le_left _ _).trans (le_of_eq ?_)
    field_simp; rw [sq, rr]

/-- **Within 16 times of any agent, from any belief that is even in the open directions**, but for a log and how nearly the least is found: any width `p`, any mean, any number `d` of directions, any number `|J| ≥ 2` that living doesn't show, any `N`. -/
theorem from_any_belief (M : Mind k H Y) (hY : 0 < Y) (hN : 0 < N) (hp : 0 < p) {f : ℝ} (hf : 0 ≤ f) (hJ : 2 ≤ J.card) (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y)
    {η : ℕ → ℝ} (hη : ∀ n, 0 ≤ η n) {σ₀ : ℕ → H → k × Bool → k → ℝ} (h₀ : ∀ n, Measurable (σ₀ n)) (hK : Keeps M a q η σ₀) (hσ : ∀ n, Measurable (σ n)) {h : H}
    (h1 : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C h)⁻¹ *ᵥ y) (h2 : ∀ y : k → ℝ, (∀ j ∉ J, y j = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ p * (y ⬝ᵥ y)) :
    ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ₀ N w h ≤ 16 * (∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h) + ENNReal.ofReal (shown J p f N + ∑ m ∈ range N, η m) := by
  have hd : 0 < Fintype.card k := lt_of_lt_of_le (by omega) (Finset.card_le_univ J)
  have hJ' : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  have up := limbs_loses M hY hN hd hp hf hη h₀ hK hs h1
  have lo := limbs_floor (σ := σ) M hY hN hd hp hJ hq hσ h2
  have fi : ENNReal.ofReal (Fintype.card k * ∑ j, M.C h j j) ≤ ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h := by
    obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
    rw [lose_is _ M (limbs_ways M hY).mtop hσ]
    exact (first_costs M hY h _).trans le_self_add
  set n : ℝ := 2 * Fintype.card k * N with hn
  have n0 : 0 ≤ n := by positivity
  set c := min (Y * √n) (n / p) with hc
  have c0 : 0 ≤ c := le_min (by positivity) (by positivity)
  have S0 : 0 ≤ shown J p f N := mul_nonneg (by positivity) (mul_nonneg (by positivity) (sum_nonneg fun i _ => by positivity))
  have C0 : 0 ≤ Fintype.card k * ∑ j, M.C h j j := mul_nonneg (by positivity) (sum_nonneg fun j _ => by have := form_nonneg (M.pos h) (Pi.single j 1); simpa using this)
  have h3 : min (3 / 2 * (Y * √n)) (n / (2 * p)) ≤ 3 / 2 * c := by
    rw [hc, mul_min_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ 3 / 2)]
    refine min_le_min le_rfl ?_
    have e : n / (2 * p) = 1 / 2 * (n / p) := by field_simp
    rw [e]; have : 0 ≤ n / p := by positivity
    linarith
  have h4 : J.card * min (3 / 2 * (Y * √n)) (n / (2 * p)) ≤ 15 * (((J.card : ℝ) - 1) / 5 * c) := by
    refine (mul_le_mul_of_nonneg_left h3 (by positivity)).trans ?_; nlinarith
  have l0 : 0 ≤ ((J.card : ℝ) - 1) / 5 * c := mul_nonneg (by linarith) c0
  refine up.trans ((ENNReal.ofReal_le_ofReal (by linarith : _ ≤ (Fintype.card k * ∑ j, M.C h j j + 15 * (((J.card : ℝ) - 1) / 5 * c)) + (shown J p f N + ∑ m ∈ range N, η m))).trans ?_)
  refine ENNReal.ofReal_add_le.trans (add_le_add ?_ le_rfl)
  rw [ENNReal.ofReal_add C0 (by positivity), ENNReal.ofReal_mul (show (0 : ℝ) ≤ 15 by norm_num)]
  refine (add_le_add fi (mul_le_mul_right lo _)).trans (le_of_eq ?_)
  rw [show ENNReal.ofReal 15 = 15 by simp]; ring
end Floor

end KeepLiving
end Bamdp

#print axioms Bamdp.KeepLiving.best_of_agents
#print axioms Bamdp.KeepLiving.keep_living
#print axioms Bamdp.KeepLiving.held_costs
#print axioms Bamdp.KeepLiving.choice_ok
#print axioms Bamdp.KeepLiving.rolling
#print axioms Bamdp.KeepLiving.rolling_ok
#print axioms Bamdp.KeepLiving.plan_held
#print axioms Bamdp.KeepLiving.own_price
#print axioms Bamdp.KeepLiving.best_by_own
#print axioms Bamdp.KeepLiving.asks_no_more
#print axioms Bamdp.KeepLiving.hasty_right
#print axioms Bamdp.KeepLiving.mean_misses
#print axioms Bamdp.KeepLiving.rate_only
#print axioms Bamdp.KeepLiving.corner_asks
#print axioms Bamdp.KeepLiving.falls
#print axioms Bamdp.KeepLiving.swaps_go_round
#print axioms Bamdp.KeepLiving.keeps_ok
#print axioms Bamdp.KeepLiving.limbs_loses
#print axioms Bamdp.KeepLiving.limbs_floor
#print axioms Bamdp.KeepLiving.from_any_belief
