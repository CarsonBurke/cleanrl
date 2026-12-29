import SelfBootstrapRegret

/-!
# Learning as lines in the turns left, and a learning reward that false claims cannot farm

Built on `SelfBootstrapRegret`.  "Episode" is the model's unit of time.

1. **Lines.**  A stretch of learning (`Course`: what to do next given what was seen, ended when it likes) has two
   numbers that name no horizon: `rate`, the mean pay an episode of the greedy rule held once it has ended, and `cost`,
   what the stretch gave up against that final rate.  They obey one-step recursions (Astra's pair).  With `L`
   episodes left, `L * rate - cost <= W L` for *every* stretch and every `L`, and some stretch of length `L` attains it.
   So the best value is the upper envelope of lines.  The horizon enters only as the place where they are read.
2. **The activation barrier is no barrier to lines.**  In `barrierModel`, where `G L = 0` for all `L <= 3`, a stretch
   of length one already shows the line `L / 2 - 3 / 2`, which is `G` at every `L >= 3`.
3. **False claims cancel.**  Reward each turn by its pay less the claimed rate, plus the change of the claim times the
   turns left.  Over a life this sums to the pay less `L` times the first claim, for *any* claims.  When claims are
   the belief's own, its mean is the learning reward of Theorem 1.  Paying only for rises can be farmed without bound.

Not shown: how to find a good stretch, nor how rates and costs seen in one place carry to another.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret

/-- A stretch of learning: stop and hold the greedy rule, or do `x` and go on by what is seen. -/
inductive Course (X O : Type*) where
  | stop : Course X O
  | go : X → (O → Course X O) → Course X O

namespace Course

/-- `c` surely ends within `L` episodes. -/
def Within {X O : Type*} : Course X O → ℕ → Prop
  | stop, _ => True
  | go _ _, 0 => False
  | go _ next, L + 1 => ∀ o, (next o).Within L

end Course

namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- Mean pay an episode of the greedy rule held after the stretch. -/
noncomputable def rate : Course X O → Belief Ω → ℝ
  | .stop, b => M.greedyPay b
  | .go x next, b => ∑ o, M.obsProb b x o * rate (next o) (M.post b x o)

/-- What the stretch gives up against its own final rate. -/
noncomputable def cost : Course X O → Belief Ω → ℝ
  | .stop, _ => 0
  | .go x next, b =>
      ∑ o, M.obsProb b x o * (cost (next o) (M.post b x o) + rate M (next o) (M.post b x o)) - M.meanPay b x

/-- One episode of a stretch, read at a horizon: the line at `L + 1` is the pay now and the lines at `L` after. -/
lemma line_go (x : X) (next : O → Course X O) (b : Belief Ω) (L : ℕ) :
    ((L + 1 : ℕ) : ℝ) * M.rate (.go x next) b - M.cost (.go x next) b =
      M.meanPay b x + ∑ o, M.obsProb b x o *
        ((L : ℝ) * M.rate (next o) (M.post b x o) - M.cost (next o) (M.post b x o)) := by
  have h : ∑ o, M.obsProb b x o *
        ((L : ℝ) * M.rate (next o) (M.post b x o) - M.cost (next o) (M.post b x o)) =
      ((L + 1 : ℕ) : ℝ) * ∑ o, M.obsProb b x o * M.rate (next o) (M.post b x o) -
        ∑ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + M.rate (next o) (M.post b x o)) := by
    rw [mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun o _ => ?_
    push_cast
    ring
  rw [h]
  simp only [rate, cost]
  ring

/-- **Some stretch attains the best value**, so `W L` is the upper envelope of the lines. -/
theorem exists_line_eq_W : ∀ (L : ℕ) (b : Belief Ω),
    ∃ c : Course X O, c.Within L ∧ (L : ℝ) * M.rate c b - M.cost c b = M.W L b
  | 0, b => ⟨.stop, trivial, by simp [rate, cost, W]⟩
  | L + 1, b => by
      obtain ⟨x, hx⟩ := M.exists_optAct L b
      choose next hin heq using fun o => exists_line_eq_W L (M.post b x o)
      exact ⟨.go x next, hin, by rw [M.line_go]; simp_rw [heq]; exact hx⟩

lemma greedyPay_le_mean_after (b : Belief Ω) (x : X) :
    M.greedyPay b ≤ ∑ o, M.obsProb b x o * M.greedyPay (M.post b x o) := by
  rw [← M.meanPay_greedyAct b, ← M.posterior_martingale_pay b x (M.greedyAct b)]
  gcongr with o
  · exact M.obsProb_nonneg b x o
  · exact M.meanPay_le_greedyPay _ _

/-- Learning never lowers the final rate. -/
theorem greedyPay_le_rate : ∀ (c : Course X O) (b : Belief Ω), M.greedyPay b ≤ M.rate c b
  | .stop, _ => le_refl _
  | .go x next, b => by
      refine (M.greedyPay_le_mean_after b x).trans ?_
      simp only [rate]
      gcongr with o
      · exact M.obsProb_nonneg b x o
      · exact greedyPay_le_rate (next o) (M.post b x o)

/-- Learning is never free against the rate it ends with. -/
theorem cost_nonneg : ∀ (c : Course X O) (b : Belief Ω), 0 ≤ M.cost c b
  | .stop, _ => le_refl _
  | .go x next, b => by
      have h : M.greedyPay b ≤
          ∑ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + M.rate (next o) (M.post b x o)) := by
        refine (M.greedyPay_le_mean_after b x).trans ?_
        gcongr with o
        · exact M.obsProb_nonneg b x o
        · linarith [cost_nonneg (next o) (M.post b x o), M.greedyPay_le_rate (next o) (M.post b x o)]
      simp only [cost]
      linarith [M.meanPay_le_greedyPay b x]

/-- **A stretch prices every life**, even one shorter than itself (Neon): what is not yet repaid only counts against it. -/
theorem line_le_W : ∀ (c : Course X O) (L : ℕ) (b : Belief Ω), (L : ℝ) * M.rate c b - M.cost c b ≤ M.W L b
  | .stop, L, b => by
      have h := M.learningValue_nonneg L b
      simp only [G] at h
      simp only [rate, cost]
      linarith
  | .go x next, 0, b => by
      have := M.cost_nonneg (.go x next) b
      simp only [Nat.cast_zero, zero_mul, W]
      linarith
  | .go x next, L + 1, b => by
      rw [M.line_go]
      refine le_trans ?_ (M.W_succ_ge L b x)
      gcongr with o
      · exact M.obsProb_nonneg b x o
      · exact line_le_W (next o) L (M.post b x o)

/-- **When a stretch is worth its cost.**  A gain in rate, once seen, pays at every life long enough. -/
theorem learningValue_ge_line (c : Course X O) (L : ℕ) (b : Belief Ω) :
    (L : ℝ) * (M.rate c b - M.greedyPay b) - M.cost c b ≤ M.G L b := by
  have := M.line_le_W c L b
  simp only [G]
  linarith

/-- Mean over what is seen of the shaped reward, with the belief's own greedy pay as the claim, is Theorem 1's
present cost and learning reward. -/
theorem honest_shaped_reward (L : ℕ) (b : Belief Ω) (x : X) :
    M.meanPay b x - M.greedyPay b +
        ∑ o, M.obsProb b x o * ((L : ℝ) * (M.greedyPay (M.post b x o) - M.greedyPay b)) =
      M.adv b x + ∑ o, M.obsProb b x o * M.learnReward L b (M.post b x o) := by
  have h1 : ∑ o, M.obsProb b x o * ((L : ℝ) * (M.greedyPay (M.post b x o) - M.greedyPay b)) =
      (L : ℝ) * ∑ o, M.obsProb b x o * M.greedyPay (M.post b x o) - (L : ℝ) * M.greedyPay b := by
    have : ∀ o, M.obsProb b x o * ((L : ℝ) * (M.greedyPay (M.post b x o) - M.greedyPay b)) =
        (L : ℝ) * (M.obsProb b x o * M.greedyPay (M.post b x o)) -
          M.obsProb b x o * ((L : ℝ) * M.greedyPay b) := fun o => by ring
    simp_rw [this, sum_sub_distrib, ← mul_sum, ← sum_mul, M.obsProb_sum_one, one_mul]
  have h2 : ∑ o, M.obsProb b x o * M.learnReward L b (M.post b x o) =
      (L : ℝ) * ∑ o, M.obsProb b x o * M.greedyPay (M.post b x o) - (L : ℝ) * M.greedyPay b := by
    have : ∀ o, M.obsProb b x o * M.learnReward L b (M.post b x o) =
        (L : ℝ) * (M.obsProb b x o * M.greedyPay (M.post b x o)) -
          (L : ℝ) * (M.obsProb b x o * M.meanPay (M.post b x o) (M.greedyAct b)) := fun o => by
      simp only [learnReward, learnYield]; ring
    simp_rw [this, sum_sub_distrib, ← mul_sum, M.posterior_martingale_pay, M.meanPay_greedyAct]
  rw [h1, h2, adv]

end EpisodicBayesModel

/-! ## The barrier model, read as a line -/

section Barrier

open EpisodicBayesModel

/-- Try the risky way once, then hold what is best. -/
def tryOnce : Course Bool Bool := .go true fun _ => .stop

theorem tryOnce_within (L : ℕ) : tryOnce.Within (L + 1) := fun _ => trivial

private lemma post_fair (o : Bool) (x : Bool) :
    barrierModel.meanPay (barrierModel.post fairPrior true o) x = barrierModel.pay o x := by
  cases o <;> cases x <;> norm_num [post, obsProb, meanPay, barrierModel, fairPrior]

private lemma greedy_after (o : Bool) :
    barrierModel.greedyPay (barrierModel.post fairPrior true o) = if o then 1 else 0 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    rw [post_fair]
    cases o <;> cases x <;> norm_num [barrierModel]
  · have h := barrierModel.meanPay_le_greedyPay (barrierModel.post fairPrior true o) o
    rw [post_fair] at h
    cases o <;> simpa [barrierModel] using h

private lemma prob_fair (o : Bool) : barrierModel.obsProb fairPrior true o = 1 / 2 := by
  cases o <;> norm_num [obsProb, barrierModel, fairPrior]

/-- One episode shows rate `1/2` at cost `3/2`, though `G L = 0` for `L <= 3`. -/
theorem tryOnce_line :
    barrierModel.rate tryOnce fairPrior = 1 / 2 ∧ barrierModel.cost tryOnce fairPrior = 3 / 2 := by
  have hm : barrierModel.meanPay fairPrior true = -1 := by
    norm_num [meanPay, barrierModel, fairPrior]
  constructor
  · simp [tryOnce, rate, prob_fair, greedy_after]
  · simp only [tryOnce, cost, rate, prob_fair, greedy_after, hm, Fintype.sum_bool]
    norm_num

/-- That line bounds the best value of every longer life from below. -/
theorem tryOnce_prices_every_life (L : ℕ) :
    ((L : ℝ) + 1 - 3) / 2 ≤ barrierModel.W (L + 1) fairPrior := by
  have h := barrierModel.line_le_W tryOnce (L + 1) fairPrior
  rw [tryOnce_line.1, tryOnce_line.2] at h
  push_cast at h
  linarith

end Barrier

/-! ## Claims that cancel -/

section Claims

/-- Pay less the claimed rate, plus the change of the claim over the turns left. -/
def shaped (L : ℕ) (pay claim : ℕ → ℝ) (t : ℕ) : ℝ :=
  pay t - claim t + ((L : ℝ) - (t + 1)) * (claim (t + 1) - claim t)

lemma shaped_partial (L : ℕ) (pay claim : ℕ → ℝ) (n : ℕ) :
    ∑ t ∈ range n, shaped L pay claim t =
      ∑ t ∈ range n, pay t - L * claim 0 + ((L : ℝ) - n) * claim n := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [sum_range_succ, ih, sum_range_succ, shaped]
      push_cast
      ring

/-- **False claims earn nothing.**  Whatever is claimed after the first, a life's shaped reward is its pay less `L` times
the first claim. -/
theorem shaped_life (L : ℕ) (pay claim : ℕ → ℝ) :
    ∑ t ∈ range L, shaped L pay claim t = ∑ t ∈ range L, pay t - L * claim 0 := by
  rw [shaped_partial]
  ring

/-- **Paying only for rises can be farmed.**  In a life without any pay, a claim that rises once and falls back earns more
than any bound, while its shaped reward is nought. -/
theorem rises_only_farmable (L : ℕ) (hL : 2 ≤ L) (B : ℝ) :
    ∃ claim : ℕ → ℝ, claim 0 = 0 ∧ (∀ t, 2 ≤ t → claim t = 0) ∧
      B ≤ ∑ t ∈ range L, ((L : ℝ) - (t + 1)) * max 0 (claim (t + 1) - claim t) ∧
      ∑ t ∈ range L, shaped L (fun _ => 0) claim t = 0 := by
  refine ⟨fun t => if t = 1 then |B| else 0, by simp, fun t ht => by simp; omega, ?_, ?_⟩
  · have hL' : (2 : ℝ) ≤ L := by exact_mod_cast hL
    have h0 : (0 : ℕ) ∈ range L := by simp; omega
    refine le_trans ?_ (single_le_sum (f := fun t : ℕ => ((L : ℝ) - (t + 1)) *
      max 0 ((if t + 1 = 1 then |B| else 0) - (if t = 1 then |B| else 0))) (fun t ht => ?_) h0)
    · simp only [Nat.cast_zero, zero_add, ite_true, zero_ne_one, ite_false, sub_zero, max_eq_right (abs_nonneg B)]
      nlinarith [le_abs_self B, abs_nonneg B]
    · have : (t : ℝ) + 1 ≤ L := by exact_mod_cast mem_range.mp ht
      exact mul_nonneg (by linarith) (le_max_left _ _)
  · rw [shaped_life]
    simp

end Claims

end SelfBootstrapRegret
