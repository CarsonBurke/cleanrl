import BamdpLinearKicks

/-!
# The mean says what living has told: no certainty held

The linear bodies with kicks of `LinearKicks`. The exact filter holds a mean and the certainty `P`, `d (d + 1) / 2` numbers for `d` keys. But what an episode tells is worked out from the list that is lived and the chances of the kicks alone, and the list is the best one for the mean, with a stray. So whoever knows the mean knows what living by it tells. Here an agent that holds no certainty at all.

**In short.** It holds `2 d` numbers and a clock: the mean `m` that stands, a sum `b` of answers times keys, and where it is in the stage (`Held`). A stage has `N_e` episodes, twice as many as the one before. Through a whole stage it lives by the SAME mean: the best list for `m`, and strays of the square `1 / (√N_e + N_e g(m))` to both sides of each act direction in turn (`ways`); `g(m)` is what the best list for `m` tells least of. At the end what the stage has told is worked out from `m` and the clock (`claim`), the next mean is `claim⁻¹ b`, and `b` is nought again.
* `by_mean`: in every linear body with any kicks whose acts reach every direction, in EVERY world `w`, for every length `N`, it loses no more than `A(w) · Σ_{n ≤ N} 1 / (√n + n g(w))`. `A` hangs on `w`, the body, the noise and the first mean, not on `N`, and grows slower than any normal belief falls off. It isn't told `N`.
* That is the sum that bounds the agent with the exact filter (`by_shown`), and the one no agent gets below but for a factor. So: one factor free of `N` beside any agent with any record, for all linear moves from nought with kicks of mean nought whose acts reach every direction (`near_by_mean`, `moves_by_mean` in `review/untilwrong/UntilWrongByMeanAny.lean`). In the order nothing is lost by not holding `P`, and what living tells for nothing is kept: a log where kicks teach everywhere, a root where nothing does.

**1. Why the mean has to stand still** (`stage_sq`). While `m` stands the ways of the stage are set, they don't hang on the answers written into `b`. So `b` is `claim · w` and chance, and what is wrong after it is only the chance of the answers and of the kicks. A mean that moves with each answer has no such line: its ways, and what it claims, hang on what it has read.
* Computed, not proved: the running mean fails. One mean, moved at each episode, its gain from `c n T(m)` and the strays' share, `T(m)` what the best list for TODAY'S mean tells. One line of place and speed (`d = 2`): no harm seen, about twice what the exact filter loses. Four lines (`d = 8`), no kicks: with `c = 1/2` it flies off in 60 lives of 60 (kicked: 12). Held within a ball it stays wrong: 40 an episode from 3000 to 10⁴, and 65 at `c = 1/10`, where the exact filter's losses are about .04. `d = 32`, no kicks: 24 of 24. The certainty of days when the mean was another is claimed along today's ways, and the directions that were told then are given up. So the mean says what living has told only while it stands.

**2. The claim** (`claim_ge`). Strays to both sides: what they cross goes. So a stage tells along every direction at least a constant times `√N_e + N_e g(m)`: what the best list shows, and where that is little the strays. Where living shows all, `g` is above nought and the strays go down like one over the number of episodes.

**3. An early mean that was wrong** (`step_one`, `chain`). How wrong a mean is sets the next stage's costs, what it tells, and the size of the kicks' chance, a square in the list. So one stage carries a square of the error to a square of the error, times `1 / √N_e`: only finitely many stages can make it worse, and that is a factor in `A(w)`, not a power of `N`. For `g(w)` against `g(m)` it is enough that `g` moves no faster than a square (`near`).
* The sum is over answers as they are, `Σ y key`. Not `Σ (y - key · m) key`: that seems better, since it writes only what is new, but there the kicks' chance is the error times the square of the list, a fourth power, and nothing here bounds it. Computed: with kicks it does fly off, in some lives of 60 at `d = 8` and in most at `d = 32`, unless the mean is held within a ball; so held it is the better one by far.

**4. What it hangs on.** Loudly:
* The moves and the chances of the kicks are KNOWN. The claim is worked out from them. With moves that must be learned nothing here holds.
* The acts must sway what is paid along every direction (`hb`), and `g` is worked out by the agent.
* `d²` isn't held from act to act. To work out `claim⁻¹ b` at the end of a stage takes room; by hand: `claim` times a list is a sum over acts, places and courses, so the solving can be done with a few lists of `d` numbers.
* The factor is bad. Computed (jobs 47990, 47992, 47993, 47995; one seed, 100, 60, 24 lives), lines of place and speed, start and noise 1, the strays' square `.3 |α|` times the one above, `N` = 10⁴ (at `d = 32`: 3000), exact filter with one ask against this agent. No kicks: 33 and 145 (`d = 2`), 634 and 3570 (`d = 8`), 2180 and 11400 (`d = 32`). Last push kicked by one: 18 and 105, 390 and 20000, 1420 and 640000. The last two are the early stages: at `d = 32` the means are still far off. New answers only, half of the past kept as the new mean claims it, within a ball: 2060 and 1900 at `d = 8`, 13000 at `d = 32` without kicks (`N` = 10⁴). With kicks at `d = 32` this too is still far off, 345000. That variant isn't in the theorem.

**What it does not say.**
* Whether fewer do: `d` numbers and a clock, with no second list. Open. The running mean of 1 is one such agent and fails; it doesn't show that all do.
* Whether a running mean does with a little more. Computed: with the mean of all lists lived held beside it, and the claim from that, it no longer flies off without kicks, but its losses go up faster than a root (`d = 8`, by 2.4 from 3000 to 10⁴; the exact filter 1.7, a root 1.8), and with kicks one life of 24 at `d = 32` did fly off.
* No size for `A(w)`; no wish for use. A stage throws away what the ones before told; that costs a constant, not the order.
* Nothing on moves that aren't known, nor on how the best list or `g` is computed.
* From memory: living by the mean with strays that go down, in stages that double, is well known for linear systems with quadratic costs (Mania, Tu, Recht; Simchowitz, Foster), there with the moves unknown and the certainty held. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
universe u
namespace Bamdp
namespace DoubtByMean
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone LinearEpisodes LinearKicks

/-- The square of a list. -/
def square {k : Type*} [Fintype k] (x : k → ℝ) : ℝ := x ⬝ᵥ x
local notation "‖" x "‖²" => square x

/-! ### A stage: the ways set before it, one sum written -/

section Stage
variable {k α O : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] {L : ℕ} {Y : ℝ} {E : Linear k α O}

lemma sq_nn (x : k → ℝ) : 0 ≤ ‖x‖² := self_nonneg' x
lemma sq_zero {x : k → ℝ} (h : ‖x‖² = 0) : x = 0 := dotProduct_self_eq_zero.1 h
lemma sq_add (u v : k → ℝ) : ‖u + v‖² = ‖u‖² + 2 * (u ⬝ᵥ v) + ‖v‖² := by simp only [square, add_dotProduct, dotProduct_add, dotProduct_comm v u]; ring
lemma sq_smul (r : ℝ) (v : k → ℝ) : ‖r • v‖² = r ^ 2 * ‖v‖² := by simp only [square, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring
lemma cauchy (u v : k → ℝ) : (u ⬝ᵥ v) ^ 2 ≤ ‖u‖² * ‖v‖² := by
  have := Finset.sum_mul_sq_le_sq_mul_sq univ u v
  simpa only [square, dotProduct, sq] using this
lemma sq_two (u v : k → ℝ) : ‖u + v‖² ≤ 2 * ‖u‖² + 2 * ‖v‖² := by
  have h := sq_nn (u - v)
  have e := sq_add u v
  have e2 := sq_add u (-v)
  rw [← sub_eq_add_neg, dotProduct_neg, show ‖-v‖² = ‖v‖² by simp [square]] at e2
  linarith
lemma sq_split (x y : k → ℝ) : ‖x‖² ≤ 2 * ‖y‖² + 2 * ‖x - y‖² := by
  have := sq_two y (x - y); rwa [add_sub_cancel] at this
lemma sq_sum (n : ℕ) (f : ℕ → k → ℝ) : ‖∑ l ∈ range n, f l‖² ≤ n * ∑ l ∈ range n, ‖f l‖² := by
  simp only [square, dotProduct, Finset.sum_apply]
  rw [Finset.sum_comm, Finset.mul_sum]
  refine sum_le_sum fun i _ => ?_
  have h := sq_card (s := range n) (f := fun l => f l i)
  rw [card_range] at h
  simpa only [sq] using h

/-- One act: what is written straight in the answer keeps its square, and the chance adds its own. -/
lemma one_act (hY : 0 < Y) (c : ℝ) (u v : k → ℝ) {a β : ℝ} (ha : 0 ≤ a) (hβ : 0 ≤ β) :
    ∫⁻ y, nrm Y c y * ENNReal.ofReal (a + β * ‖u + y • v‖²) = ENNReal.ofReal (a + β * (‖u + c • v‖² + Y ^ 2 * ‖v‖²)) := by
  have hY2 : 0 < Y ^ 2 := by positivity
  by_cases hv : ‖v‖² = 0
  · have := sq_zero hv; subst this
    simp only [smul_zero, add_zero]
    rw [show ‖(0 : k → ℝ)‖² = 0 from hv, mul_zero, add_zero]
    exact nrm_times hY2 _ _
  have v0 : 0 < ‖v‖² := lt_of_le_of_ne (sq_nn v) (Ne.symm hv)
  set b := -(u ⬝ᵥ v) / ‖v‖² with hb
  set r := ‖u‖² - (u ⬝ᵥ v) ^ 2 / ‖v‖² with hr
  have r0 : 0 ≤ r := sub_nonneg.2 ((div_le_iff₀ v0).2 (cauchy u v))
  have e : ∀ y : ℝ, ‖u + y • v‖² = r + ‖v‖² * (y - b) ^ 2 := fun y => by
    rw [sq_add, sq_smul, dotProduct_smul, smul_eq_mul, hr, hb]; field_simp; ring
  have a0 : 0 ≤ a + β * r := by positivity
  have b0 : 0 ≤ β * ‖v‖² := by positivity
  have e1 : ∀ y : ℝ, nrm Y c y * ENNReal.ofReal (a + β * ‖u + y • v‖²) = nrm Y c y * ENNReal.ofReal (a + β * r) + ENNReal.ofReal (β * ‖v‖²) * (nrm Y c y * ENNReal.ofReal ((y - b) ^ 2)) := fun y => by
    rw [e, show a + β * (r + ‖v‖² * (y - b) ^ 2) = (a + β * r) + (β * ‖v‖²) * (y - b) ^ 2 by ring, ENNReal.ofReal_add a0 (by positivity), ENNReal.ofReal_mul b0]; ring
  have m1 : Measurable fun y => nrm Y c y * ENNReal.ofReal (a + β * r) := (nrm_meas c).mul_const _
  have m2 : Measurable fun y => nrm Y c y * ENNReal.ofReal ((y - b) ^ 2) := (nrm_meas c).mul ((measurable_id.sub_const b).pow_const 2).ennreal_ofReal
  have s1 : ∫⁻ y, nrm Y c y * ENNReal.ofReal ((y - b) ^ 2) = ENNReal.ofReal ((c - b) ^ 2 + Y ^ 2) := by
    rw [ENNReal.ofReal_add (sq_nonneg _) hY2.le]; exact nrm_square hY2 c b
  have s2 : ∫⁻ y, nrm Y c y * ENNReal.ofReal (a + β * r) = ENNReal.ofReal (a + β * r) := nrm_times hY2 _ _
  simp only [e1]
  rw [lintegral_add_left m1, lintegral_const_mul _ m2, s1, s2, ← ENNReal.ofReal_mul b0, ← ENNReal.ofReal_add a0 (by positivity), e]
  congr 1; ring

/-- The acts of an episode, from the last to the first; `b` is the sum that is being written. -/
noncomputable def acts (Y : ℝ) (w : k → ℝ) (z : ℕ → k → ℝ) (F : (k → ℝ) → ℝ≥0∞) : ℕ → (k → ℝ) → ℝ≥0∞
  | 0, b => F b
  | l + 1, b => ∫⁻ y, nrm Y (z l ⬝ᵥ w) y * acts Y w z F l (b + y • z l)

lemma acts_mono {w : k → ℝ} {z : ℕ → k → ℝ} {F G : (k → ℝ) → ℝ≥0∞} (h : ∀ b, F b ≤ G b) : ∀ l b, acts Y w z F l b ≤ acts Y w z G l b
  | 0, _ => h _
  | l + 1, _ => lintegral_mono fun _ => mul_le_mul_right (acts_mono h l _) _

lemma acts_sq (hY : 0 < Y) (w : k → ℝ) (z : ℕ → k → ℝ) (X : Matrix k k ℝ) (r : k → ℝ) {a β : ℝ} (ha : 0 ≤ a) (hβ : 0 ≤ β) : ∀ l b,
    acts Y w z (fun b => ENNReal.ofReal (a + β * ‖X *ᵥ b + r‖²)) l b = ENNReal.ofReal (a + β * (‖X *ᵥ b + r + ∑ i ∈ range l, (z i ⬝ᵥ w) • X *ᵥ z i‖² + Y ^ 2 * ∑ i ∈ range l, ‖X *ᵥ z i‖²)) := by
  intro l
  induction l with
  | zero => intro b; simp [acts]
  | succ l ih =>
    intro b
    simp only [acts, ih]
    set s := ∑ i ∈ range l, (z i ⬝ᵥ w) • X *ᵥ z i with hs
    set t := ∑ i ∈ range l, ‖X *ᵥ z i‖² with ht
    have t0 : 0 ≤ t := sum_nonneg fun _ _ => sq_nn _
    have e : ∀ y : ℝ, a + β * (‖X *ᵥ (b + y • z l) + r + s‖² + Y ^ 2 * t) = (a + β * (Y ^ 2 * t)) + β * ‖(X *ᵥ b + r + s) + y • X *ᵥ z l‖² := fun y => by
      rw [show X *ᵥ (b + y • z l) + r + s = (X *ᵥ b + r + s) + y • X *ᵥ z l by rw [mulVec_add, mulVec_smul]; abel]; ring
    simp only [e]
    rw [one_act hY _ _ _ (by positivity) hβ, sum_range_succ, sum_range_succ, ← hs, ← ht, add_assoc (X *ᵥ b + r) s]
    congr 1; ring

/-- What an episode tells, in the mean over its courses; without the noise. -/
noncomputable def tells (E : Linear k α O) (L : ℕ) (u : α → ℝ) : Matrix k k ℝ := ∑ o, E.p o • ∑ l ∈ range L, vecMulVec ((E.body L).key l u o) ((E.body L).key l u o)

/-- How much of the keys of a list comes through `X`. -/
noncomputable def through (E : Linear k α O) (L : ℕ) (X : Matrix k k ℝ) (u : α → ℝ) : ℝ := ∑ o, E.p o * ∑ l ∈ range L, ‖X *ᵥ (E.body L).key l u o‖²

lemma through_nn (X : Matrix k k ℝ) (u) : 0 ≤ through E L X u := sum_nonneg fun o _ => mul_nonneg (E.nn o) (sum_nonneg fun _ _ => sq_nn _)

/-- `j` episodes of a stage, the way `A i` with `i` left after it, and then `F` of the sum. -/
noncomputable def written (E : Linear k α O) (Y : ℝ) (L : ℕ) (w : k → ℝ) (A : ℕ → α → ℝ) (cost : ℕ → ℝ) (F : (k → ℝ) → ℝ≥0∞) : ℕ → (k → ℝ) → ℝ≥0∞
  | 0, b => F b
  | j + 1, b => ENNReal.ofReal (cost j) + ∑ o, ENNReal.ofReal (E.p o) * acts Y w (fun l => (E.body L).key l (A j) o) (written E Y L w A cost F j) L b

/-- The kicks: a sum over the courses, their mean off. -/
lemma courses (u : k → ℝ) (v : O → k → ℝ) : ∑ o, E.p o * ‖u + v o‖² ≤ ‖u + ∑ o, E.p o • v o‖² + ∑ o, E.p o * ‖v o‖² := by
  have e : ∑ o, E.p o * ‖u + v o‖² = ‖u‖² + 2 * (u ⬝ᵥ ∑ o, E.p o • v o) + ∑ o, E.p o * ‖v o‖² := by
    simp only [sq_add, mul_add, sum_add_distrib, ← Finset.sum_mul, E.one, one_mul, dotProduct_sum, dotProduct_smul, smul_eq_mul, mul_sum]
    congr 2; exact Finset.sum_congr rfl fun o _ => by ring
  rw [e, sq_add]; linarith [sq_nn (∑ o, E.p o • v o)]

lemma tells_through (X : Matrix k k ℝ) (u : α → ℝ) (w : k → ℝ) : X *ᵥ (tells E L u *ᵥ w) = ∑ o, E.p o • ∑ l ∈ range L, ((E.body L).key l u o ⬝ᵥ w) • X *ᵥ (E.body L).key l u o := by
  simp only [tells, sum_mulVec, mulVec_sum, smul_mulVec, mulVec_smul, vecMulVec_mulVec, op_smul_eq_smul]

/-- **A stage**: `Σ y · key` with the ways set before it. What is wrong after it is the chance of the answers and of the kicks. -/
lemma stage_sq (hY : 0 < Y) (w : k → ℝ) (A : ℕ → α → ℝ) {cost : ℕ → ℝ} (hc : ∀ j, 0 ≤ cost j) (X : Matrix k k ℝ) {a β ζ : ℝ} (ha : 0 ≤ a) (hβ : 0 ≤ β) (hζ : 0 ≤ ζ) (n : ℕ)
    (hz : ∀ j < n, ∀ l < L, ∀ o, ‖(E.body L).key l (A j) o‖² ≤ ζ) : ∀ j ≤ n, ∀ b,
    written E Y L w A cost (fun b => ENNReal.ofReal (a + β * ‖X *ᵥ b - w‖²)) j b ≤
      ENNReal.ofReal (∑ i ∈ range j, cost i + a + β * (‖X *ᵥ b - w + ∑ i ∈ range j, X *ᵥ (tells E L (A i) *ᵥ w)‖² + (Y ^ 2 + L * ζ * ‖w‖²) * ∑ i ∈ range j, through E L X (A i))) := by
  intro j
  induction j with
  | zero => intro _ b; simp [written]
  | succ j ih =>
    intro hj b
    have w0 := sq_nn w
    set S := ∑ i ∈ range j, cost i with hS
    have S0 : 0 ≤ S := sum_nonneg fun i _ => hc i
    set R := ∑ i ∈ range j, X *ᵥ (tells E L (A i) *ᵥ w) with hR
    set V := (Y ^ 2 + L * ζ * ‖w‖²) * ∑ i ∈ range j, through E L X (A i) with hV
    have V0 : 0 ≤ V := mul_nonneg (by positivity) (sum_nonneg fun i _ => through_nn _ _)
    set z : O → ℕ → k → ℝ := fun o l => (E.body L).key l (A j) o with hzz
    set v : O → k → ℝ := fun o => ∑ l ∈ range L, (z o l ⬝ᵥ w) • X *ᵥ z o l with hv
    set u := X *ᵥ b + (-w + R) with hu
    have a1 : 0 ≤ S + a + β * V := by positivity
    have h1 : ∀ o, acts Y w (z o) (written E Y L w A cost (fun b => ENNReal.ofReal (a + β * ‖X *ᵥ b - w‖²)) j) L b ≤ ENNReal.ofReal (S + a + β * V + β * (‖u + v o‖² + Y ^ 2 * ∑ l ∈ range L, ‖X *ᵥ z o l‖²)) := fun o => by
      refine (acts_mono (fun b => (ih (by omega) b).trans (le_of_eq ?_)) L b).trans (acts_sq hY w (z o) X (-w + R) a1 hβ L b).le
      rw [show X *ᵥ b - w + R = X *ᵥ b + (-w + R) by abel]; congr 1; ring
    have v1 : ∀ o, ‖v o‖² ≤ L * ζ * ‖w‖² * ∑ l ∈ range L, ‖X *ᵥ z o l‖² := fun o => by
      refine (sq_sum L _).trans ?_
      rw [mul_assoc, mul_assoc, ← mul_assoc ζ, mul_sum _ _ (ζ * ‖w‖²)]
      refine mul_le_mul_of_nonneg_left (sum_le_sum fun l hl => ?_) (Nat.cast_nonneg _)
      rw [sq_smul]
      refine mul_le_mul_of_nonneg_right ((cauchy _ _).trans ?_) (sq_nn _)
      exact mul_le_mul_of_nonneg_right (hz j (by omega) l (mem_range.1 hl) o) w0
    have e1 : ∑ o, E.p o • v o = X *ᵥ (tells E L (A j) *ᵥ w) := (tells_through X (A j) w).symm
    rw [written]
    calc _ ≤ ENNReal.ofReal (cost j) + ∑ o, ENNReal.ofReal (E.p o) * ENNReal.ofReal (S + a + β * V + β * (‖u + v o‖² + Y ^ 2 * ∑ l ∈ range L, ‖X *ᵥ z o l‖²)) := by gcongr with o; exact h1 o
      _ = ENNReal.ofReal (cost j + ∑ o, E.p o * (S + a + β * V + β * (‖u + v o‖² + Y ^ 2 * ∑ l ∈ range L, ‖X *ᵥ z o l‖²))) := by
        have p0 : ∀ o, 0 ≤ S + a + β * V + β * (‖u + v o‖² + Y ^ 2 * ∑ l ∈ range L, ‖X *ᵥ z o l‖²) := fun o => by
          have := sq_nn (u + v o); have : 0 ≤ ∑ l ∈ range L, ‖X *ᵥ z o l‖² := sum_nonneg fun _ _ => sq_nn _
          positivity
        rw [ENNReal.ofReal_add (hc j) (sum_nonneg fun o _ => mul_nonneg (E.nn o) (p0 o)), ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (E.nn o) (p0 o)]
        congr 1; exact Finset.sum_congr rfl fun o _ => (ENNReal.ofReal_mul (E.nn o)).symm
      _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        have e2 : ∑ o, E.p o * (S + a + β * V + β * (‖u + v o‖² + Y ^ 2 * ∑ l ∈ range L, ‖X *ᵥ z o l‖²)) = S + a + β * V + β * (∑ o, E.p o * ‖u + v o‖² + Y ^ 2 * through E L X (A j)) := by
          simp only [mul_add, sum_add_distrib, ← Finset.sum_mul, E.one, one_mul, through, mul_sum]
          congr 1; congr 1
          · exact Finset.sum_congr rfl fun o _ => by ring
          · exact Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun l _ => by ring
        have c1 := courses (E := E) u v
        rw [e1] at c1
        have c2 : ∑ o, E.p o * ‖v o‖² ≤ L * ζ * ‖w‖² * through E L X (A j) := by
          rw [through, mul_sum]; exact sum_le_sum fun o _ => by have := mul_le_mul_of_nonneg_left (v1 o) (E.nn o); linarith
        rw [e2, sum_range_succ, sum_range_succ, sum_range_succ, ← hS, ← hR]
        rw [show X *ᵥ b - w + (R + X *ᵥ (tells E L (A j) *ᵥ w)) = u + X *ᵥ (tells E L (A j) *ᵥ w) by rw [hu]; abel]
        have c3 := mul_le_mul_of_nonneg_left (add_le_add_right c2 (‖u + X *ᵥ (tells E L (A j) *ᵥ w)‖²)) hβ
        have c4 := mul_le_mul_of_nonneg_left c1 hβ
        rw [mul_add (Y ^ 2 + L * ζ * ‖w‖²), ← hV]
        nlinarith

/-- What comes through the inverse of all that is told is no more than one part in `lam` along each key. -/
lemma all_through (A : ℕ → α → ℝ) (n : ℕ) {lam : ℝ} (hl : 0 < lam) (hP : (∑ i ∈ range n, tells E L (A i)).PosDef) (h : ∀ y, lam * ‖y‖² ≤ y ⬝ᵥ (∑ i ∈ range n, tells E L (A i)) *ᵥ y) :
    ∑ i ∈ range n, through E L (∑ i ∈ range n, tells E L (A i))⁻¹ (A i) ≤ Fintype.card k / lam := by
  set P := ∑ i ∈ range n, tells E L (A i) with hPd
  have f : ∀ y, y ⬝ᵥ P *ᵥ y = ∑ i ∈ range n, ∑ o, E.p o * ∑ l ∈ range L, ((E.body L).key l (A i) o ⬝ᵥ y) ^ 2 := fun y => by
    simp only [hPd, tells, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, smul_eq_mul, form_vec]
  have g : ∀ z : k → ℝ, ‖P⁻¹ *ᵥ z‖² = ∑ j, (z ⬝ᵥ P⁻¹ *ᵥ Pi.single j 1) ^ 2 := fun z => by
    rw [square, dotProduct]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [form_swap hP.inv.1, single_one_dotProduct, sq]
  have one : ∀ j, (P⁻¹ *ᵥ Pi.single j 1) ⬝ᵥ P *ᵥ (P⁻¹ *ᵥ Pi.single j 1) ≤ 1 / lam := fun j => by
    set e : k → ℝ := Pi.single j 1 with he
    set y := P⁻¹ *ᵥ e with hy
    have h1 : y ⬝ᵥ P *ᵥ y = y ⬝ᵥ e := by rw [hy, (undo hP _).1]
    have h2 := cauchy y e
    have h3 : ‖e‖² = 1 := by rw [square, he, single_one_dotProduct, Pi.single_eq_same]
    have h4 := h y
    rw [h3, mul_one, ← h1] at h2
    have h5 : 0 ≤ y ⬝ᵥ P *ᵥ y := (mul_nonneg hl.le (sq_nn y)).trans h4
    rw [le_div_iff₀ hl]
    by_contra h6
    have h7 : 0 < y ⬝ᵥ P *ᵥ y := by by_contra h; nlinarith
    nlinarith
  calc _ = ∑ j, (P⁻¹ *ᵥ Pi.single j 1) ⬝ᵥ P *ᵥ (P⁻¹ *ᵥ Pi.single j 1) := by
        simp only [through, g, f, mul_sum]
        rw [Finset.sum_comm' (t' := univ) (s' := fun _ => range n) (by simp)]
        rw [Finset.sum_comm (s := (univ : Finset k))]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_comm (s := (univ : Finset k))]
        refine Finset.sum_congr rfl fun o _ => ?_
        rw [Finset.sum_comm (s := (univ : Finset k))]
    _ ≤ ∑ _j : k, 1 / lam := sum_le_sum fun j _ => one j
    _ = _ := by simp [div_eq_mul_inv]
end Stage


/-! ### The agent, and what it claims to know -/

section Agent
variable {k α O : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Nonempty α] [Fintype O] {L : ℕ} {Y : ℝ}

/-- How many episodes the stage `e` has: twice the numbers in a list, and doubled each time. -/
def long (α : Type*) [Fintype α] (e : ℕ) : ℕ := 2 ^ e * (Fintype.card α * 2)
/-- The strays in turn, each to both sides. -/
noncomputable def turn (E : Linear k α O) (i : ℕ) : α → ℝ := (if i % 2 = 0 then (1 : ℝ) else -1) • E.root ((Fintype.equivFin α).symm ⟨i / 2 % Fintype.card α, Nat.mod_lt _ Fintype.card_pos⟩)
/-- The square of a stray, by the mean and the clock. -/
noncomputable def small (α : Type*) [Fintype α] (g : (k → ℝ) → ℝ) (e : ℕ) (m : k → ℝ) : ℝ := (√(long α e : ℝ) + long α e * g m)⁻¹
/-- **What the agent lives** with `i` episodes of the stage left after it: the best list for the mean that stands, and a stray. -/
noncomputable def ways (E : Linear k α O) (L : ℕ) (g : (k → ℝ) → ℝ) (e : ℕ) (m : k → ℝ) (i : ℕ) : α → ℝ := E.best L m + √(small α g e m) • turn E i
/-- **The doubt by the mean**: what the stage `e` tells, worked out from the mean that stands and the clock. It isn't held. -/
noncomputable def claim (E : Linear k α O) (L : ℕ) (g : (k → ℝ) → ℝ) (e : ℕ) (m : k → ℝ) : Matrix k k ℝ := ∑ i ∈ range (long α e), tells E L (ways E L g e m i)
/-- The next mean. -/
noncomputable def after (E : Linear k α O) (L : ℕ) (g : (k → ℝ) → ℝ) (e : ℕ) (m b : k → ℝ) : k → ℝ := (claim E L g e m)⁻¹ *ᵥ b

variable {E : Linear k α O} {g : (k → ℝ) → ℝ}

lemma long_pos (e : ℕ) : 1 ≤ long α e := Nat.succ_le_of_lt (Nat.mul_pos (by positivity) (Nat.mul_pos Fintype.card_pos (by norm_num)))
lemma long_succ (e : ℕ) : long α (e + 1) = 2 * long α e := by rw [long, long, pow_succ]; ring

lemma turn_two (i : ℕ) : turn E (2 * i + 1) = -turn E (2 * i) := by
  unfold turn
  rw [ite_eq_right (by omega), ite_eq_left (by omega), neg_smul]
  simp only [show (2 * i + 1) / 2 = i by omega, show 2 * i / 2 = i by omega]

lemma by_twos {A : Type*} [AddCommMonoid A] (f : ℕ → A) (n : ℕ) : ∑ i ∈ range (n * 2), f i = ∑ i ∈ range n, (f (2 * i) + f (2 * i + 1)) := by
  induction n with
  | zero => simp
  | succ n ih => rw [show (n + 1) * 2 = n * 2 + 1 + 1 by ring, sum_range_succ, sum_range_succ, ih, sum_range_succ, mul_comm n 2, add_assoc]

lemma turn_none (n : ℕ) : ∑ i ∈ range (n * 2), turn E i = 0 := by
  rw [by_twos]; exact Finset.sum_eq_zero fun i _ => by rw [turn_two, add_neg_cancel]

lemma by_rounds (c n : ℕ) (f : ℕ → ℝ) : ∑ i ∈ range (n * c), f (i % c) = n * ∑ i ∈ range c, f i := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.succ_mul, sum_range_add, ih]
    have : ∑ x ∈ range c, f ((n * c + x) % c) = ∑ i ∈ range c, f i := Finset.sum_congr rfl fun x hx => by
      rw [mul_comm n c, Nat.mul_add_mod, Nat.mod_eq_of_lt (mem_range.1 hx)]
    rw [this]; push_cast; ring

/-- In a stage every stray is lived as often as the next. -/
lemma turn_all (e : ℕ) (x : α → ℝ) : ∑ i ∈ range (long α e), (x ⬝ᵥ turn E i) ^ 2 = long α e / Fintype.card α * ∑ a, (x ⬝ᵥ E.root a) ^ 2 := by
  have c0 : 0 < Fintype.card α := Fintype.card_pos
  set f : ℕ → ℝ := fun i => (x ⬝ᵥ E.root ((Fintype.equivFin α).symm ⟨i % Fintype.card α, Nat.mod_lt _ c0⟩)) ^ 2 with hf
  have e1 : ∀ i, (x ⬝ᵥ turn E i) ^ 2 = f (i / 2 % Fintype.card α) := fun i => by
    simp only [hf, turn, Nat.mod_mod]
    split_ifs
    · rw [one_smul]
    · rw [neg_one_smul, dotProduct_neg, neg_sq]
  have e2 : ∑ i ∈ range (Fintype.card α), f i = ∑ a, (x ⬝ᵥ E.root a) ^ 2 := by
    rw [← Equiv.sum_comp (Fintype.equivFin α).symm, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (⟨(i : ℕ) % Fintype.card α, Nat.mod_lt _ c0⟩ : Fin (Fintype.card α)) = i := Fin.ext (Nat.mod_eq_of_lt i.2)
    simp only [hf, this]
  rw [long, ← mul_assoc, by_twos]
  simp only [e1, show ∀ i, 2 * i / 2 = i from fun i => by omega, show ∀ i, (2 * i + 1) / 2 = i from fun i => by omega, ← two_mul]
  rw [← mul_sum, by_rounds, e2]
  push_cast
  have : (Fintype.card α : ℝ) ≠ 0 := by positivity
  field_simp

lemma turn_one (i : ℕ) : turn E i ⬝ᵥ E.H *ᵥ turn E i = 1 := by
  unfold turn
  split_ifs <;> simp [mulVec_neg, root_one]

lemma small_pos (hg : ∀ m, 0 ≤ g m) (e m) : 0 < small α g e m := by
  have h1 : 0 < √(long α e : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast long_pos e)
  have := hg m
  unfold small; positivity

lemma root_long (e : ℕ) : 1 ≤ √(long α e : ℝ) := Real.one_le_sqrt.2 (by exact_mod_cast long_pos e)

lemma small_one (hg : ∀ m, 0 ≤ g m) (e m) : small α g e m ≤ 1 := by
  refine inv_le_one_of_one_le₀ ?_
  have := hg m
  have := root_long (α := α) e
  have : 0 ≤ (long α e : ℝ) * g m := by positivity
  linarith

lemma tells_form (u : α → ℝ) (y : k → ℝ) : y ⬝ᵥ tells E L u *ᵥ y = ∑ o, E.p o * ∑ l ∈ range L, ((E.body L).key l u o ⬝ᵥ y) ^ 2 := by
  simp only [tells, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, smul_eq_mul, form_vec]

/-- What the claim holds at least, along every direction, once strays go to both sides. -/
lemma claim_ge (hY : 0 < Y) {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) (T : Tells E Y L g) (hL : 0 < L) (e : ℕ) (m y : k → ℝ) :
    min (Y ^ 2) (β / (L * Fintype.card α)) / 4 * (√(long α e : ℝ) + long α e * g m) * ‖y‖² ≤ y ⬝ᵥ claim E L g e m *ᵥ y := by
  set N : ℝ := (long α e : ℝ) with hN
  set x := small α g e m with hx
  have x0 : 0 < x := small_pos T.nn e m
  have N1 : 1 ≤ N := by rw [hN]; exact_mod_cast long_pos (α := α) e
  set c : ℝ := (Fintype.card α : ℝ) with hc
  have c0 : 0 < c := by rw [hc]; exact_mod_cast (Fintype.card_pos : 0 < Fintype.card α)
  have L0 : (0 : ℝ) < L := by exact_mod_cast hL
  have hY2 : 0 < Y ^ 2 := by positivity
  set κ := min (Y ^ 2) (β / (L * c)) with hκ
  have κ0 : 0 < κ := lt_min hY2 (by positivity)
  have y0 := sq_nn y
  have g0 := T.nn m
  -- by course and act
  have key : ∀ l o i, (E.body L).key l (ways E L g e m i) o ⬝ᵥ y = (E.body L).key l (E.best L m) o ⬝ᵥ y + √x * (((E.Z l o)ᵀ *ᵥ y) ⬝ᵥ turn E i) := fun l o i => by
    have h := E.key_sub (L := L) l (ways E L g e m i) (E.best L m) o
    have h2 : (E.body L).key l (ways E L g e m i) o = (E.body L).key l (E.best L m) o + E.Z l o *ᵥ (√x • turn E i) := by
      rw [← sub_eq_iff_eq_add', h, ways, add_sub_cancel_left]
    rw [h2, add_dotProduct, mulVec_smul, smul_dotProduct, smul_eq_mul, mulVec_transpose, ← dotProduct_mulVec, dotProduct_comm y]
  have none : ∀ z : α → ℝ, ∑ i ∈ range (long α e), z ⬝ᵥ turn E i = 0 := fun z => by
    rw [← dotProduct_sum, long, ← mul_assoc, turn_none, dotProduct_zero]
  have inner : ∀ l o, ∑ i ∈ range (long α e), ((E.body L).key l (ways E L g e m i) o ⬝ᵥ y) ^ 2 = N * ((E.body L).key l (E.best L m) o ⬝ᵥ y) ^ 2 + x * (N / c * ∑ a, ((E.Z l o *ᵥ E.root a) ⬝ᵥ y) ^ 2) := fun l o => by
    simp only [key, add_sq, mul_pow, Real.sq_sqrt x0.le, sum_add_distrib, ← mul_sum, turn_all]
    rw [none, mul_zero, mul_zero, add_zero, sum_const, card_range, nsmul_eq_mul]
    congr 3
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [mulVec_transpose, ← dotProduct_mulVec, dotProduct_comm]
  have total : y ⬝ᵥ claim E L g e m *ᵥ y = N * ∑ o, E.p o * ∑ l ∈ range L, ((E.body L).key l (E.best L m) o ⬝ᵥ y) ^ 2 + x * (N / c * ∑ o, E.p o * ∑ l ∈ range L, ∑ a, ((E.Z l o *ᵥ E.root a) ⬝ᵥ y) ^ 2) := by
    rw [claim, sum_mulVec, dotProduct_sum]
    simp only [tells_form]
    rw [Finset.sum_comm]
    have e2 : ∀ o, ∑ i ∈ range (long α e), E.p o * ∑ l ∈ range L, ((E.body L).key l (ways E L g e m i) o ⬝ᵥ y) ^ 2 = E.p o * ∑ l ∈ range L, (N * ((E.body L).key l (E.best L m) o ⬝ᵥ y) ^ 2 + x * (N / c * ∑ a, ((E.Z l o *ᵥ E.root a) ⬝ᵥ y) ^ 2)) := fun o => by
      rw [← mul_sum, Finset.sum_comm]; congr 1; exact Finset.sum_congr rfl fun l _ => inner l o
    rw [Finset.sum_congr rfl fun o _ => e2 o, mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
    refine Finset.sum_congr rfl fun o _ => ?_
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum]; ring
  have first : Y ^ 2 * (g m * ‖y‖²) ≤ ∑ o, E.p o * ∑ l ∈ range L, ((E.body L).key l (E.best L m) o ⬝ᵥ y) ^ 2 := by
    refine (mul_le_mul_of_nonneg_left (T.tells m y) hY2.le).trans (le_of_eq ?_)
    simp only [shows, told_form, mul_sum]
    exact Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun l _ => by field_simp
  have second : β / L * ‖y‖² ≤ ∑ o, E.p o * ∑ l ∈ range L, ∑ a, ((E.Z l o *ᵥ E.root a) ⬝ᵥ y) ^ 2 := by
    have h1 := (hb y).trans (bend_lone hY y)
    have h2 : (L : ℝ) * Y ^ 2 * ∑ i, ∑ o, E.p o * (y ⬝ᵥ lone E Y L (E.root i) o *ᵥ y) = L * ∑ o, E.p o * ∑ l ∈ range L, ∑ a, ((E.Z l o *ᵥ E.root a) ⬝ᵥ y) ^ 2 := by
      simp only [lone_form]
      rw [mul_assoc, Finset.sum_comm, mul_sum _ _ (Y ^ 2)]
      congr 1
      refine Finset.sum_congr rfl fun o _ => ?_
      rw [Finset.sum_comm (s := range L), mul_sum, mul_sum]
      exact Finset.sum_congr rfl fun a _ => by field_simp
    rw [h2] at h1
    rw [div_mul_eq_mul_div, div_le_iff₀ L0, mul_comm _ (L : ℝ)]; exact h1
  rw [total]
  have k1 : κ ≤ Y ^ 2 := min_le_left _ _
  have k2 : κ ≤ β / (L * c) := min_le_right _ _
  set s := √N with hs
  have s0 : 0 < s := by have := root_long (α := α) e; rw [← hN, ← hs] at this; linarith
  have ss : s ^ 2 = N := Real.sq_sqrt (by linarith)
  set v := s + N * g m with hv
  have v0 : 0 < v := by positivity
  have hxv : x = v⁻¹ := rfl
  have a1 : v / 4 ≤ N * g m + N * x := by
    rw [hxv, ← div_eq_mul_inv, ← sub_nonneg]
    have : N * g m + N / v - v / 4 = (4 * (N * g m) * v + 4 * N - v ^ 2) / (4 * v) := by field_simp
    rw [this]
    refine div_nonneg ?_ (by positivity)
    have h3 : 0 ≤ s * (N * g m) := by positivity
    have h4 : 0 ≤ (N * g m) ^ 2 := sq_nonneg _
    rw [hv]; nlinarith
  calc κ / 4 * v * ‖y‖² = κ * (v / 4) * ‖y‖² := by ring
    _ ≤ κ * (N * g m + N * x) * ‖y‖² := by gcongr
    _ = N * (κ * (g m * ‖y‖²)) + x * (N * (κ * ‖y‖²)) := by ring
    _ ≤ N * (Y ^ 2 * (g m * ‖y‖²)) + x * (N * (β / (L * c) * ‖y‖²)) := by gcongr
    _ = N * (Y ^ 2 * (g m * ‖y‖²)) + x * (N / c * (β / L * ‖y‖²)) := by field_simp
    _ ≤ _ := by gcongr

lemma claim_pos (hY : 0 < Y) {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) (T : Tells E Y L g) (hL : 0 < L) (e : ℕ) (m : k → ℝ) : (claim E L g e m).PosDef := by
  have h0 : (claim E L g e m).PosSemidef := by
    refine posSemidef_sum _ fun i _ => posSemidef_sum _ fun o _ => (posSemidef_sum _ fun l _ => ?_).smul (E.nn o)
    simpa using posSemidef_vecMulVec_self_star ((E.body L).key l (ways E L g e m i) o)
  refine Matrix.PosDef.of_dotProduct_mulVec_pos h0.1 fun y hy => ?_
  rw [star_trivial]
  refine lt_of_lt_of_le ?_ (claim_ge hY hβ hb T hL e m y)
  have h1 := root_long (α := α) e
  have h2 := T.nn m
  have h3 : 0 < ‖y‖² := lt_of_le_of_ne (sq_nn y) fun h => hy (sq_zero h.symm)
  have L0 : (0 : ℝ) < L := by exact_mod_cast hL
  have c0 : (0 : ℝ) < Fintype.card α := by exact_mod_cast (Fintype.card_pos : 0 < Fintype.card α)
  have : 0 < min (Y ^ 2) (β / (L * Fintype.card α)) := lt_min (by positivity) (by positivity)
  positivity

lemma mat_sq (A : Matrix k k ℝ) (x : k → ℝ) : ‖A *ᵥ x‖² ≤ (∑ i, ‖A i‖²) * ‖x‖² := by
  rw [square, dotProduct, Finset.sum_mul]
  exact sum_le_sum fun i _ => by rw [← sq]; exact cauchy (A i) x

/-- How long the keys are: no more than the mean that is lived for asks. -/
lemma key_size (hg : ∀ m, 0 ≤ g m) : ∃ ζ : ℝ, 0 < ζ ∧ ∀ e m i, ∀ l < L, ∀ o, ‖(E.body L).key l (ways E L g e m i) o‖² ≤ ζ * (1 + ‖m‖²) := by
  set c : ℕ → O → k → ℝ := fun l o => E.c l o - E.Z l o *ᵥ (E.H⁻¹ *ᵥ E.q) with hc
  set M : ℕ → O → Matrix k k ℝ := fun l o => E.Z l o * E.H⁻¹ * (E.slope L)ᵀ with hM
  set f : ℕ → O → ℝ := fun l o => 4 * ‖c l o‖² + 4 * ∑ a, ‖E.Z l o *ᵥ E.root a‖² + 2 * ∑ i, ‖M l o i‖² with hf
  have f0 : ∀ l o, 0 ≤ f l o := fun l o => by
    have := sq_nn (c l o)
    have : 0 ≤ ∑ a, ‖E.Z l o *ᵥ E.root a‖² := sum_nonneg fun _ _ => sq_nn _
    have : 0 ≤ ∑ i, ‖M l o i‖² := sum_nonneg fun _ _ => sq_nn _
    simp only [hf]; positivity
  refine ⟨1 + ∑ l ∈ range L, ∑ o, f l o, by have := sum_nonneg fun l (_ : l ∈ range L) => sum_nonneg fun o (_ : o ∈ univ) => f0 l o; positivity, fun e m i l hl o => ?_⟩
  have x0 := small_pos (α := α) hg e m
  have x1 := small_one (α := α) hg e m
  set x := small α g e m
  have m0 := sq_nn m
  have h1 : (E.body L).key l (ways E L g e m i) o = (c l o + √x • E.Z l o *ᵥ turn E i) + M l o *ᵥ m := by
    change E.c l o + E.Z l o *ᵥ (E.best L m + √x • turn E i) = _
    simp only [hc, hM, Linear.best, mulVec_add, mulVec_smul, mulVec_sub, ← mulVec_mulVec]; abel
  have h2 : ‖E.Z l o *ᵥ turn E i‖² ≤ ∑ a, ‖E.Z l o *ᵥ E.root a‖² := by
    have h : ‖E.Z l o *ᵥ turn E i‖² = ‖E.Z l o *ᵥ E.root ((Fintype.equivFin α).symm ⟨i / 2 % Fintype.card α, Nat.mod_lt _ Fintype.card_pos⟩)‖² := by
      unfold turn; split_ifs <;> simp [mulVec_neg, square]
    rw [h]
    exact single_le_sum (f := fun a => ‖E.Z l o *ᵥ E.root a‖²) (fun _ _ => sq_nn _) (mem_univ _)
  have h3 : ‖√x • E.Z l o *ᵥ turn E i‖² ≤ ∑ a, ‖E.Z l o *ᵥ E.root a‖² := by
    rw [sq_smul, Real.sq_sqrt x0.le]
    exact (mul_le_of_le_one_left (sq_nn _) x1).trans h2
  have h4 : f l o ≤ ∑ l ∈ range L, ∑ o, f l o :=
    (single_le_sum (f := fun o => f l o) (fun o _ => f0 l o) (mem_univ o)).trans (single_le_sum (f := fun l => ∑ o, f l o) (fun l _ => sum_nonneg fun o _ => f0 l o) (mem_range.2 hl))
  have h5 := sq_two (c l o + √x • E.Z l o *ᵥ turn E i) (M l o *ᵥ m)
  have h6 := sq_two (c l o) (√x • E.Z l o *ᵥ turn E i)
  have h7 := mat_sq (M l o) m
  have h8 : 0 ≤ ∑ i, ‖M l o i‖² := sum_nonneg fun _ _ => sq_nn _
  have h9 : 0 ≤ ‖c l o‖² := sq_nn _
  have h10 : 0 ≤ ∑ a, ‖E.Z l o *ᵥ E.root a‖² := sum_nonneg fun _ _ => sq_nn _
  rw [h1]
  calc _ ≤ f l o * (1 + ‖m‖²) := by
        simp only [hf]; nlinarith [mul_nonneg h9 m0, mul_nonneg h10 m0]
    _ ≤ _ := by gcongr; linarith

/-- What an episode of the stage gives away. -/
lemma ways_cost (hg : ∀ m, 0 ≤ g m) (w : k → ℝ) (e m i) : E.peak L w - (E.body L).pay w (ways E L g e m i) ≤ (∑ i, ‖E.bend L i‖²) * ‖m - w‖² + small α g e m := by
  have x0 := small_pos (α := α) hg e m
  set x := small α g e m
  set u := E.best L m - E.best L w with hu
  set d := √x • turn E i with hd
  have h1 : d ⬝ᵥ E.H *ᵥ d = x := by
    rw [hd, mulVec_smul, dotProduct_smul, smul_dotProduct, turn_one, smul_eq_mul, smul_eq_mul, mul_one, Real.mul_self_sqrt x0.le]
  have h2 : u ⬝ᵥ E.H *ᵥ u = ∑ i, (E.bend L i ⬝ᵥ (m - w)) ^ 2 := by
    have h := E.loses_square (L := L) w (E.best L m)
    have h3 := E.peak_is (L := L) w m
    have h4 : (E.body L).pay w (E.best L m) = E.peak L m + (E.body L).keys (E.best L m) ⬝ᵥ (w - m) := by rw [Linear.peak, Body.pay, Body.pay, dotProduct_sub]; ring
    rw [← E.bend_sq] at h3
    have h5 : ∑ i, (E.bend L i ⬝ᵥ (m - w)) ^ 2 = ∑ i, (E.bend L i ⬝ᵥ (w - m)) ^ 2 := Finset.sum_congr rfl fun i _ => by rw [dotProduct_sub, dotProduct_sub]; ring
    rw [h5, hu]; linarith
  have h3 : ∑ i, (E.bend L i ⬝ᵥ (m - w)) ^ 2 ≤ (∑ i, ‖E.bend L i‖²) * ‖m - w‖² := by
    rw [Finset.sum_mul]; exact sum_le_sum fun i _ => cauchy _ _
  rw [E.loses_square, ways, show E.best L m + √x • turn E i - E.best L w = u + d by rw [hu, hd]; abel]
  have h4 := E.form_nn (u - d)
  simp only [mulVec_sub, mulVec_add, dotProduct_sub, dotProduct_add, sub_dotProduct, add_dotProduct] at h4 ⊢
  linarith
end Agent


/-! ### Stage after stage -/

section Chain
variable {k α O : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Nonempty α] [Fintype O] {L : ℕ} {Y : ℝ}

/-- What a way gives away in the world `w`. -/
noncomputable def gives (E : Linear k α O) (L : ℕ) (w : k → ℝ) (u : α → ℝ) : ℝ := E.peak L w - (E.body L).pay w u

/-- A stage from its start, the mean `m` standing, and then `f` of the next mean. -/
noncomputable def step (E : Linear k α O) (Y : ℝ) (L : ℕ) (g : (k → ℝ) → ℝ) (w : k → ℝ) (e : ℕ) (f : (k → ℝ) → ℝ≥0∞) (m : k → ℝ) : ℝ≥0∞ :=
  written E Y L w (ways E L g e m) (fun i => gives E L w (ways E L g e m i)) (fun b => f (after E L g e m b)) (long α e) 0

/-- `i` stages from the stage `e` on, and then `f` of the mean. -/
noncomputable def go (E : Linear k α O) (Y : ℝ) (L : ℕ) (g : (k → ℝ) → ℝ) (w : k → ℝ) : ℕ → ℕ → ((k → ℝ) → ℝ≥0∞) → (k → ℝ) → ℝ≥0∞
  | 0, _, f => f
  | i + 1, e, f => step E Y L g w e (go E Y L g w i (e + 1) f)

variable {E : Linear k α O} {g : (k → ℝ) → ℝ} {w : k → ℝ}

lemma written_mono {A : ℕ → α → ℝ} {c : ℕ → ℝ} {F G : (k → ℝ) → ℝ≥0∞} (h : ∀ b, F b ≤ G b) : ∀ j b, written E Y L w A c F j b ≤ written E Y L w A c G j b
  | 0, b => h b
  | j + 1, b => by
    simp only [written]
    gcongr with o
    exact acts_mono (written_mono h j) L b

lemma step_mono {f f' : (k → ℝ) → ℝ≥0∞} (h : ∀ m, f m ≤ f' m) (e m) : step E Y L g w e f m ≤ step E Y L g w e f' m := written_mono (fun _ => h _) _ _

lemma go_mono {f f' : (k → ℝ) → ℝ≥0∞} (h : ∀ m, f m ≤ f' m) : ∀ i e m, go E Y L g w i e f m ≤ go E Y L g w i e f' m
  | 0, _, m => h m
  | i + 1, e, m => step_mono (go_mono h i (e + 1)) e m

lemma go_last (f : (k → ℝ) → ℝ≥0∞) : ∀ i e, go E Y L g w (i + 1) e f = go E Y L g w i e (step E Y L g w (e + i) f)
  | 0, _ => rfl
  | i + 1, e => by
    rw [go, go_last f i (e + 1), go, show e + 1 + i = e + (i + 1) by ring]

lemma gives_nn (u : α → ℝ) : 0 ≤ gives E L w u := sub_nonneg.2 (E.pay_le w u)

/-- **One stage**: what it costs, and how wrong the next mean is, by how wrong the one was that stood. -/
lemma step_one (hY : 0 < Y) {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) (T : Tells E Y L g) (hL : 0 < L) :
    ∃ C K : ℝ, 0 < C ∧ 0 ≤ K ∧ ∀ w e m, ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → step E Y L g w e (fun m => ENNReal.ofReal (a + b * ‖m - w‖²)) m ≤
      ENNReal.ofReal (long α e * (K * ‖m - w‖² + small α g e m) + a + b * (C * (1 + ‖w‖²) ^ 2 * ((1 + ‖m - w‖²) * small α g e m))) := by
  obtain ⟨ζ, ζ0, hζ⟩ := key_size (E := E) (L := L) (α := α) T.nn
  have L0 : (0 : ℝ) < L := by exact_mod_cast hL
  have c0 : (0 : ℝ) < Fintype.card α := by exact_mod_cast (Fintype.card_pos : 0 < Fintype.card α)
  set κ := min (Y ^ 2) (β / (L * Fintype.card α)) with hκ
  have κ0 : 0 < κ := lt_min (by positivity) (by positivity)
  refine ⟨(Y ^ 2 + 2 * L * ζ) * (4 * (Fintype.card k + 1) / κ), ∑ i, ‖E.bend L i‖², by positivity, sum_nonneg fun _ _ => sq_nn _, fun w e m a b ha hb0 => ?_⟩
  set P := claim E L g e m with hP
  set x := small α g e m with hx
  have x0 : 0 < x := small_pos T.nn e m
  have pP : P.PosDef := claim_pos hY hβ hb T hL e m
  have m0 := sq_nn m
  have w0 := sq_nn w
  set δ := ‖m - w‖² with hδ
  have δ0 : 0 ≤ δ := sq_nn _
  have h1 := stage_sq (E := E) (L := L) hY w (ways E L g e m) (cost := fun i => gives E L w (ways E L g e m i)) (fun i => gives_nn _) P⁻¹ ha hb0 (show 0 ≤ ζ * (1 + ‖m‖²) by positivity) (long α e) (fun j _ l hl o => hζ e m j l hl o) (long α e) le_rfl 0
  refine h1.trans (ENNReal.ofReal_le_ofReal ?_)
  have e1 : P⁻¹ *ᵥ (0 : k → ℝ) - w + ∑ i ∈ range (long α e), P⁻¹ *ᵥ (tells E L (ways E L g e m i) *ᵥ w) = 0 := by
    rw [← mulVec_sum, ← sum_mulVec, ← claim, ← hP, (undo pP w).2, mulVec_zero]; abel
  have lam0 : 0 < κ / 4 * (√(long α e : ℝ) + long α e * g m) := by
    have := root_long (α := α) e; have := T.nn m; positivity
  have h2 := all_through (E := E) (L := L) (ways E L g e m) (long α e) lam0 pP (fun y => claim_ge hY hβ hb T hL e m y)
  rw [← claim, ← hP] at h2
  have e2 : (Fintype.card k : ℝ) / (κ / 4 * (√(long α e : ℝ) + long α e * g m)) = 4 * Fintype.card k / κ * x := by
    rw [hx, small, div_mul_eq_mul_div, div_div_eq_mul_div, ← div_div, div_eq_mul_inv _ (_ + _)]
    ring
  rw [e2] at h2
  have h3 : ∑ i ∈ range (long α e), gives E L w (ways E L g e m i) ≤ long α e * ((∑ i, ‖E.bend L i‖²) * δ + x) := by
    refine (sum_le_sum fun i _ => ways_cost T.nn w e m i).trans (le_of_eq ?_)
    rw [sum_const, card_range, nsmul_eq_mul]
  have h4 : ‖m‖² ≤ 2 * ‖w‖² + 2 * δ := sq_split m w
  have t0 : 0 ≤ ∑ i ∈ range (long α e), through E L P⁻¹ (ways E L g e m i) := sum_nonneg fun _ _ => through_nn _ _
  have h5 : Y ^ 2 + L * (ζ * (1 + ‖m‖²)) * ‖w‖² ≤ (Y ^ 2 + 2 * L * ζ) * ((1 + ‖w‖²) ^ 2 * (1 + δ)) := by
    have a1 : 1 ≤ (1 + ‖w‖²) ^ 2 * (1 + δ) := by nlinarith [mul_nonneg w0 δ0]
    have a2 : (1 + ‖m‖²) * ‖w‖² ≤ 2 * ((1 + ‖w‖²) ^ 2 * (1 + δ)) := by
      have : (1 + ‖m‖²) * ‖w‖² ≤ (1 + (2 * ‖w‖² + 2 * δ)) * ‖w‖² := by gcongr
      refine this.trans ?_
      have := mul_nonneg w0 δ0
      have := mul_nonneg (mul_nonneg w0 w0) δ0
      nlinarith
    calc _ = Y ^ 2 * 1 + L * ζ * ((1 + ‖m‖²) * ‖w‖²) := by ring
      _ ≤ Y ^ 2 * ((1 + ‖w‖²) ^ 2 * (1 + δ)) + L * ζ * (2 * ((1 + ‖w‖²) ^ 2 * (1 + δ))) := by gcongr
      _ = _ := by ring
  rw [e1, show ‖(0 : k → ℝ)‖² = 0 by simp [square], zero_add]
  have h6 : (Y ^ 2 + L * (ζ * (1 + ‖m‖²)) * ‖w‖²) * ∑ i ∈ range (long α e), through E L P⁻¹ (ways E L g e m i) ≤ (Y ^ 2 + 2 * L * ζ) * (4 * (Fintype.card k + 1) / κ) * (1 + ‖w‖²) ^ 2 * ((1 + δ) * x) := by
    calc _ ≤ (Y ^ 2 + 2 * L * ζ) * ((1 + ‖w‖²) ^ 2 * (1 + δ)) * (4 * (Fintype.card k + 1) / κ * x) := by
          refine mul_le_mul h5 (h2.trans ?_) t0 (by positivity)
          gcongr; linarith
      _ = _ := by ring
  have h7 := mul_le_mul_of_nonneg_left h6 hb0
  linarith

/-! ### By stages -/

/-- `1 +` how wrong a mean may be, coarsely. -/
noncomputable def grown (δ : ℝ) (q : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1 + δ
  | j + 1 => (1 + q j) * grown δ q j
/-- How wrong the mean of a stage is, by the root alone. -/
noncomputable def coarse (δ : ℝ) (q : ℕ → ℝ) : ℕ → ℝ
  | 0 => δ
  | j + 1 => q j * grown δ q j
/-- How wrong it is, by what the best list shows. -/
noncomputable def fine (δ : ℝ) (q : ℕ → ℝ) (Q R : ℝ) (rt s : ℕ → ℝ) : ℕ → ℝ
  | 0 => δ
  | j + 1 => Q * (2 + (R + 2) * (rt j * coarse δ q j)) * s j

lemma grown_nn {δ : ℝ} (hδ : 0 ≤ δ) {q : ℕ → ℝ} (hq : ∀ j, 0 ≤ q j) : ∀ j, 0 ≤ grown δ q j
  | 0 => by unfold grown; linarith
  | j + 1 => by unfold grown; exact mul_nonneg (by linarith [hq j]) (grown_nn hδ hq j)
lemma coarse_nn {δ : ℝ} (hδ : 0 ≤ δ) {q : ℕ → ℝ} (hq : ∀ j, 0 ≤ q j) : ∀ j, 0 ≤ coarse δ q j
  | 0 => hδ
  | j + 1 => mul_nonneg (hq j) (grown_nn hδ hq j)

/-- **All stages.** No mean over means is written out: what is asked of the last mean is carried back, stage by stage. -/
lemma chain {C K R : ℝ} (hC : 0 < C) (hK : 0 ≤ K) (hR : 0 ≤ R) (T : Tells E Y L g) (near : ∀ m w, g w ≤ 2 * g m + R * ‖m - w‖²) (w m₀ : k → ℝ)
    (one : ∀ e m, ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → step E Y L g w e (fun m => ENNReal.ofReal (a + b * ‖m - w‖²)) m ≤
      ENNReal.ofReal (long α e * (K * ‖m - w‖² + small α g e m) + a + b * (C * (1 + ‖w‖²) ^ 2 * ((1 + ‖m - w‖²) * small α g e m)))) :
    let Q := C * (1 + ‖w‖²) ^ 2
    let rt : ℕ → ℝ := fun j => √(long α j : ℝ)
    let q : ℕ → ℝ := fun j => Q * (rt j)⁻¹
    let s : ℕ → ℝ := fun j => small α g j w
    let δ := ‖m₀ - w‖²
    ∀ i, ∀ A B H G : ℝ, 0 ≤ A → 0 ≤ B → 0 ≤ H → 0 ≤ G →
      go E Y L g w i 0 (fun m => ENNReal.ofReal (A + B * ‖m - w‖² + H * ‖m - w‖² + G * (1 + ‖m - w‖²))) m₀ ≤
        ENNReal.ofReal (A + B * fine δ q Q R rt s i + H * coarse δ q i + G * grown δ q i + ∑ j ∈ range i, long α j * (K * fine δ q Q R rt s j + (2 + R * (rt j * coarse δ q j)) * s j)) := by
  intro Q rt q s δ i
  have w0 := sq_nn w
  have Q0 : 0 < Q := by positivity
  have rt1 : ∀ j, 1 ≤ rt j := fun j => root_long j
  have rt0 : ∀ j, 0 < rt j := fun j => lt_of_lt_of_le one_pos (rt1 j)
  have q0 : ∀ j, 0 ≤ q j := fun j => by have := rt0 j; positivity
  have s0 : ∀ j, 0 < s j := fun j => small_pos T.nn j w
  have δ0 : 0 ≤ δ := sq_nn _
  induction i with
  | zero => intro A B H G _ _ _ _; simp [go, fine, coarse, grown, δ]
  | succ i ih =>
    intro A B H G hA hB hH hG
    rw [go_last, zero_add]
    have N1 : (1 : ℝ) ≤ long α i := by exact_mod_cast long_pos (α := α) i
    set N : ℝ := (long α i : ℝ) with hN
    have sr : rt i ^ 2 = N := Real.sq_sqrt (by linarith)
    have ri := rt0 i
    have ri1 := rt1 i
    have si := s0 i
    have hs : s i = (rt i + N * g w)⁻¹ := rfl
    have gw := T.nn w
    have vw : 0 < rt i + N * g w := by positivity
    have each : ∀ m, step E Y L g w i (fun m => ENNReal.ofReal (A + B * ‖m - w‖² + H * ‖m - w‖² + G * (1 + ‖m - w‖²))) m ≤
        ENNReal.ofReal ((A + 2 * N * s i + 2 * B * Q * s i) + (N * K) * ‖m - w‖² + (N * (R * rt i * s i) + B * Q * ((R + 2) * rt i) * s i) * ‖m - w‖² + (H * q i + G * (1 + q i)) * (1 + ‖m - w‖²)) := fun m => by
      have h1 := one i m (A + G) (B + H + G) (by linarith) (by linarith)
      have e1 : (fun m => ENNReal.ofReal (A + B * ‖m - w‖² + H * ‖m - w‖² + G * (1 + ‖m - w‖²))) = fun m : k → ℝ => ENNReal.ofReal (A + G + (B + H + G) * ‖m - w‖²) := by
        funext m; congr 1; ring
      rw [e1]
      refine h1.trans (ENNReal.ofReal_le_ofReal ?_)
      set t := ‖m - w‖² with ht
      have t0 : 0 ≤ t := sq_nn _
      set x := small α g i m with hx
      have x0 : 0 < x := small_pos T.nn i m
      have gm := T.nn m
      have vm : 0 < rt i + N * g m := by positivity
      have hxe : x = (rt i + N * g m)⁻¹ := rfl
      -- the size by the mean and by the world
      have a1 : x ≤ (2 + R * rt i * t) * s i := by
        rw [hxe, hs, ← div_eq_mul_inv, inv_eq_one_div, div_le_div_iff₀ vm vw, one_mul]
        have n := near m w
        have h2 : N * g w ≤ N * (2 * g m + R * t) := by gcongr
        have h3 : 0 ≤ R * rt i * t * (N * g m) := by positivity
        have h4 : R * rt i * t * rt i = N * (R * t) := by rw [← sr]; ring
        nlinarith
      have a2 : x ≤ (rt i)⁻¹ := by
        rw [hxe]; exact inv_anti₀ ri (by have : 0 ≤ N * g m := by positivity
                                         linarith)
      have a3 : t * x ≤ 2 * rt i * t * s i := by
        have h2 : (rt i)⁻¹ ≤ 2 * rt i * s i := by
          rw [hs, ← div_eq_mul_inv, inv_eq_one_div, div_le_div_iff₀ ri vw, one_mul, mul_assoc, ← sq, sr]
          have h3 : N * g w ≤ N * 1 := by gcongr; exact T.one w
          have h4 : rt i ≤ N := by rw [← sr]; nlinarith
          linarith
        calc t * x ≤ t * (2 * rt i * s i) := by gcongr; exact a2.trans h2
          _ = _ := by ring
      have b1 : (1 + t) * x ≤ (2 + (R + 2) * rt i * t) * s i := by nlinarith
      have b2 : Q * ((1 + t) * x) ≤ q i * (1 + t) := by
        calc _ ≤ Q * ((1 + t) * (rt i)⁻¹) := by gcongr
          _ = _ := by simp only [q]; ring
      have c1 : N * x ≤ N * ((2 + R * rt i * t) * s i) := by gcongr
      have c2 : B * (Q * ((1 + t) * x)) ≤ B * (Q * ((2 + (R + 2) * rt i * t) * s i)) := by gcongr
      have c3 := mul_le_mul_of_nonneg_left b2 hH
      have c4 := mul_le_mul_of_nonneg_left b2 hG
      nlinarith
    have q1 := q0 i
    refine (go_mono each i 0 m₀).trans ((ih _ _ _ _ (by positivity) (by positivity) (by positivity) (by positivity)).trans (le_of_eq ?_))
    congr 1
    rw [sum_range_succ, fine, coarse, grown, ← hN]
    ring
end Chain

/-! ### No more than any bell bears -/

section Tame
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- Below every `C exp (ε |w|²)`. -/
def Tame (f : (k → ℝ) → ℝ) : Prop := ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∀ w, f w ≤ C * Real.exp (ε * ‖w‖²)

lemma Tame.le {f f' : (k → ℝ) → ℝ} (h : Tame f) (hf : ∀ w, f' w ≤ f w) : Tame f' := fun ε hε => by
  obtain ⟨C, C0, hC⟩ := h ε hε; exact ⟨C, C0, fun w => (hf w).trans (hC w)⟩
lemma Tame.const (c : ℝ) : Tame (k := k) fun _ => c := fun ε hε => ⟨|c| + 1, by positivity, fun w => by
  have h1 : 1 ≤ Real.exp (ε * ‖w‖²) := Real.one_le_exp (mul_nonneg hε.le (sq_nn w))
  have := le_abs_self c
  nlinarith [abs_nonneg c]⟩
lemma Tame.add {f f' : (k → ℝ) → ℝ} (h : Tame f) (h' : Tame f') : Tame fun w => f w + f' w := fun ε hε => by
  obtain ⟨C, C0, hC⟩ := h ε hε; obtain ⟨D, D0, hD⟩ := h' ε hε
  exact ⟨C + D, by positivity, fun w => by have := hC w; have := hD w; linarith⟩
lemma Tame.mul {f f' : (k → ℝ) → ℝ} (h : Tame f) (h' : Tame f') (h0 : ∀ w, 0 ≤ f' w) : Tame fun w => f w * f' w := fun ε hε => by
  obtain ⟨C, C0, hC⟩ := h (ε / 2) (by positivity); obtain ⟨D, D0, hD⟩ := h' (ε / 2) (by positivity)
  refine ⟨C * D, by positivity, fun w => (mul_le_mul (hC w) (hD w) (h0 w) (by positivity)).trans (le_of_eq ?_)⟩
  rw [show ε * ‖w‖² = ε / 2 * ‖w‖² + ε / 2 * ‖w‖² by ring, Real.exp_add]; ring
lemma Tame.size : Tame (k := k) fun w => 1 + ‖w‖² := fun ε hε => ⟨1 + 1 / ε, by positivity, fun w => by
  have h1 := Real.add_one_le_exp (ε * ‖w‖²)
  have h2 := sq_nn w
  have h3 : 0 ≤ ε * ‖w‖² := by positivity
  calc 1 + ‖w‖² ≤ (1 + 1 / ε) * (ε * ‖w‖² + 1) := by
        have : (1 + 1 / ε) * (ε * ‖w‖² + 1) = 1 + ‖w‖² + ε * ‖w‖² + 1 / ε := by field_simp; ring
        rw [this]; have : 0 < 1 / ε := by positivity
        linarith
    _ ≤ _ := by gcongr⟩
lemma Tame.root_exp (c : ℝ) : Tame (k := k) fun w => Real.exp (c * √(1 + ‖w‖²)) := fun ε hε => ⟨Real.exp (c ^ 2 / (4 * ε) + ε), Real.exp_pos _, fun w => by
  rw [← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  have h2 := sq_nn w
  have h3 := Real.sq_sqrt (show 0 ≤ 1 + ‖w‖² by linarith)
  have h4 : c ^ 2 / (4 * ε) + ε * √(1 + ‖w‖²) ^ 2 - c * √(1 + ‖w‖²) = ε * (√(1 + ‖w‖²) - c / (2 * ε)) ^ 2 := by field_simp; ring
  have h5 : 0 ≤ ε * (√(1 + ‖w‖²) - c / (2 * ε)) ^ 2 := by positivity
  rw [h3] at h4
  linarith⟩

/-- A product of `1 + Q rʲ` is no more than an exponential of the fourth root. -/
lemma product_le {Q r : ℝ} (hQ : 0 ≤ Q) (hr : 0 < r) (h1 : r < 1) {q : ℕ → ℝ} (q0 : ∀ j, 0 ≤ q j) (hq : ∀ j, q j ≤ Q * r ^ j) (i : ℕ) : ∏ j ∈ range i, (1 + q j) ≤ Real.exp (4 * √(√Q) / (1 - √(√r))) := by
  set ρ := √(√r) with hρ
  have ρ0 : 0 < ρ := Real.sqrt_pos.2 (Real.sqrt_pos.2 hr)
  have ρ4 : ρ ^ 4 = r := by rw [show ρ ^ 4 = (ρ ^ 2) ^ 2 by ring, hρ, Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt hr.le]
  have ρ1 : ρ < 1 := by by_contra h; have := one_le_pow₀ (not_lt.1 h) (n := 4); linarith
  set z := √(√Q) with hz
  have z0 : 0 ≤ z := Real.sqrt_nonneg _
  have z4 : z ^ 4 = Q := by rw [show z ^ 4 = (z ^ 2) ^ 2 by ring, hz, Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt hQ]
  have each : ∀ j, 1 + q j ≤ Real.exp (4 * (z * ρ ^ j)) := fun j => by
    have t0 : 0 ≤ z * ρ ^ j := by positivity
    have e1 : (z * ρ ^ j) ^ 4 = Q * r ^ j := by rw [mul_pow, z4, ← pow_mul, mul_comm j, pow_mul, ρ4]
    have h2 : 1 + (z * ρ ^ j) ^ 4 ≤ (z * ρ ^ j + 1) ^ 4 := by
      have : (z * ρ ^ j + 1) ^ 4 = (z * ρ ^ j) ^ 4 + 4 * (z * ρ ^ j) ^ 3 + 6 * (z * ρ ^ j) ^ 2 + 4 * (z * ρ ^ j) + 1 := by ring
      rw [this]; have : 0 ≤ 4 * (z * ρ ^ j) ^ 3 + 6 * (z * ρ ^ j) ^ 2 + 4 * (z * ρ ^ j) := by positivity
      linarith
    calc _ ≤ 1 + (z * ρ ^ j) ^ 4 := by rw [e1]; linarith [hq j]
      _ ≤ (z * ρ ^ j + 1) ^ 4 := h2
      _ ≤ Real.exp (z * ρ ^ j) ^ 4 := pow_le_pow_left₀ (by positivity) (Real.add_one_le_exp _) 4
      _ = _ := by rw [← Real.exp_natCast_mul]; norm_num
  calc _ ≤ ∏ j ∈ range i, Real.exp (4 * (z * ρ ^ j)) := Finset.prod_le_prod₀ (fun j _ => by linarith [q0 j]) fun j _ => each j
    _ = Real.exp (∑ j ∈ range i, 4 * (z * ρ ^ j)) := (Real.exp_sum _ _).symm
    _ ≤ _ := by
      refine Real.exp_le_exp.2 ?_
      rw [← mul_sum, ← mul_sum, ← mul_assoc, mul_div_assoc, div_eq_mul_inv, ← mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      have h3 := geom_sum_mul ρ i
      have h4 : 0 < 1 - ρ := by linarith
      rw [← one_div, le_div_iff₀ h4]
      have : 0 ≤ ρ ^ i := by positivity
      linarith
end Tame


/-! ### All in one number for the world -/

section Sums
variable {k α O : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Nonempty α] [Fintype O] {L : ℕ} {Y : ℝ} {E : Linear k α O} {g : (k → ℝ) → ℝ}

lemma grown_prod (δ : ℝ) (q : ℕ → ℝ) : ∀ j, grown δ q j = (1 + δ) * ∏ i ∈ range j, (1 + q i)
  | 0 => by simp [grown]
  | j + 1 => by rw [grown, grown_prod δ q j, prod_range_succ]; ring

lemma root_grows (e : ℕ) : √(2 : ℝ) ^ e ≤ √(long α e : ℝ) := by
  have h : √(2 : ℝ) ^ e = √((2 : ℝ) ^ e) := by
    rw [eq_comm, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), ← mul_pow, Real.mul_self_sqrt (by norm_num)]
  rw [h]
  refine Real.sqrt_le_sqrt ?_
  have : 1 ≤ Fintype.card α * 2 := Nat.succ_le_of_lt (Nat.mul_pos Fintype.card_pos (by norm_num))
  have h2 : 2 ^ e ≤ long α e := Nat.le_mul_of_pos_right _ this
  exact_mod_cast h2

/-- **All stages, in one number for the world**, that grows slower than every bell falls. -/
lemma stages (hY : 0 < Y) {β R : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) (T : Tells E Y L g) (hL : 0 < L) (hR : 0 ≤ R) (near : ∀ m w, g w ≤ 2 * g m + R * ‖m - w‖²) (m₀ : k → ℝ) :
    ∃ A : (k → ℝ) → ℝ, Tame A ∧ (∀ w, 0 ≤ A w) ∧ ∀ w i, go E Y L g w i 0 (fun _ => 0) m₀ ≤ ENNReal.ofReal (A w * ∑ j ∈ range i, long α j * small α g j w) := by
  obtain ⟨C, K, C0, K0, one⟩ := step_one hY hβ hb T hL
  set r : ℝ := (√2)⁻¹ with hr
  have two : 1 < √(2 : ℝ) := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have r0 : 0 < r := by positivity
  have r1 : r < 1 := inv_lt_one_of_one_lt₀ two
  set c : ℝ := 4 * √(√C) / (1 - √(√r)) with hc
  set Q : (k → ℝ) → ℝ := fun w => C * (1 + ‖w‖²) ^ 2 with hQ
  set δ : (k → ℝ) → ℝ := fun w => ‖m₀ - w‖² with hδ
  set Γ : (k → ℝ) → ℝ := fun w => (1 + δ w) * Real.exp (c * √(1 + ‖w‖²)) with hΓ
  set M : ℝ := (long α 0 : ℝ) with hM
  set Λ : (k → ℝ) → ℝ := fun w => M * δ w + 2 * (Q w * Γ w) with hΛ
  set Υ : (k → ℝ) → ℝ := fun w => 2 * M * δ w + 2 * (Q w * (2 + (R + 2) * Λ w)) with hΥ
  have M0 : 1 ≤ M := by rw [hM]; exact_mod_cast long_pos (α := α) 0
  have w0 : ∀ w : k → ℝ, 0 ≤ ‖w‖² := sq_nn
  have d0 : ∀ w, 0 ≤ δ w := fun w => sq_nn _
  have Q0 : ∀ w, 0 < Q w := fun w => by have := w0 w; positivity
  have G0 : ∀ w, 0 ≤ Γ w := fun w => by have := d0 w; positivity
  have La0 : ∀ w, 0 ≤ Λ w := fun w => by have := d0 w; have := Q0 w; have := G0 w; positivity
  have U0 : ∀ w, 0 ≤ Υ w := fun w => by have := d0 w; have := Q0 w; have := La0 w; positivity
  have tδ : Tame δ := (((Tame.const (2 * ‖m₀‖²)).add ((Tame.const 2).mul Tame.size fun w => by linarith [w0 w])).le fun w => by
    have h := sq_split (m₀ - w) m₀
    have e : ‖m₀ - w - m₀‖² = ‖w‖² := by rw [show m₀ - w - m₀ = -w by abel]; simp [square]
    rw [e] at h; simp only [hδ]; linarith)
  have tQ : Tame Q := ((Tame.const C).mul (Tame.size.mul Tame.size fun w => by linarith [w0 w]) fun w => by have := w0 w; positivity).le fun w => by simp only [hQ]; rw [sq]
  have tG : Tame Γ := ((Tame.const 1).add tδ).mul (Tame.root_exp c) fun w => (Real.exp_pos _).le
  have tL : Tame Λ := ((Tame.const M).mul tδ d0).add ((Tame.const 2).mul (tQ.mul tG G0) fun w => mul_nonneg (Q0 w).le (G0 w))
  have tU : Tame Υ := ((Tame.const (2 * M)).mul tδ d0).add ((Tame.const 2).mul (tQ.mul ((Tame.const 2).add ((Tame.const (R + 2)).mul tL La0)) fun w => by have := La0 w; positivity) fun w => by have := La0 w; have := Q0 w; positivity)
  refine ⟨fun w => K * Υ w + (2 + R * Λ w), ((Tame.const K).mul tU U0).add ((Tame.const 2).add ((Tame.const R).mul tL La0)), fun w => by have := U0 w; have := La0 w; positivity, fun w i => ?_⟩
  have h := chain (E := E) (Y := Y) C0 K0 hR T near w m₀ (one w) i 0 0 0 0 le_rfl le_rfl le_rfl le_rfl
  simp only [zero_mul, zero_add, add_zero, ENNReal.ofReal_zero] at h
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  rw [mul_sum]
  set rt : ℕ → ℝ := fun j => √(long α j : ℝ) with hrt
  set q : ℕ → ℝ := fun j => C * (1 + ‖w‖²) ^ 2 * (rt j)⁻¹ with hq
  set s : ℕ → ℝ := fun j => small α g j w with hs
  have rt1 : ∀ j, 1 ≤ rt j := fun j => root_long j
  have rt0 : ∀ j, 0 < rt j := fun j => lt_of_lt_of_le one_pos (rt1 j)
  have q0 : ∀ j, 0 ≤ q j := fun j => by have := rt0 j; have := w0 w; positivity
  have s0 : ∀ j, 0 < s j := fun j => small_pos T.nn j w
  have dw := d0 w
  have ww := w0 w
  have gr : ∀ j, grown (δ w) q j ≤ Γ w := fun j => by
    rw [grown_prod]
    refine mul_le_mul_of_nonneg_left ((product_le (Q0 w).le r0 r1 q0 (fun j => ?_) j).trans (Real.exp_le_exp.2 (le_of_eq ?_))) (by linarith)
    · have h1 : (rt j)⁻¹ ≤ r ^ j := by rw [hr, inv_pow]; exact inv_anti₀ (by positivity) (root_grows j)
      have := (Q0 w).le
      exact mul_le_mul_of_nonneg_left h1 this
    · have e1 : √(√(Q w)) = √(√C) * √(1 + ‖w‖²) := by
        simp only [hQ]
        rw [Real.sqrt_mul C0.le, Real.sqrt_sq (by linarith), Real.sqrt_mul (Real.sqrt_nonneg _)]
      rw [e1, hc]; ring
  have rts : ∀ j, rt (j + 1) ≤ 2 * rt j := fun j => by
    simp only [hrt]
    rw [long_succ]; push_cast
    rw [Real.sqrt_mul (by norm_num)]
    have : √(2 : ℝ) ≤ 2 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
    gcongr
  have co : ∀ j, rt j * coarse (δ w) q j ≤ Λ w := fun j => by
    have g1 := G0 w; have g2 := Q0 w
    cases j with
    | zero =>
      have h1 : rt 0 ≤ M := by
        have h2 : rt 0 ^ 2 = M := Real.sq_sqrt (by linarith)
        have := rt1 0; nlinarith
      have : rt 0 * δ w ≤ M * δ w := by gcongr
      simp only [coarse, hΛ]
      have : 0 ≤ 2 * (Q w * Γ w) := by positivity
      linarith
    | succ j =>
      have h1 := rt0 j
      have h2 : rt (j + 1) * (rt j)⁻¹ ≤ 2 := by rw [← div_eq_mul_inv, div_le_iff₀ h1]; exact rts j
      have h3 := grown_nn dw q0 j
      have h4 : 0 ≤ rt (j + 1) * (rt j)⁻¹ := by have := rt0 (j + 1); positivity
      have h5 : 0 ≤ M * δ w := by positivity
      calc _ = rt (j + 1) * (rt j)⁻¹ * (Q w * grown (δ w) q j) := by simp only [coarse, hq, hQ]; ring
        _ ≤ 2 * (Q w * Γ w) := by gcongr; exact gr j
        _ ≤ _ := by simp only [hΛ]; linarith
  have gw := T.nn w
  have ss : ∀ j, s j ≤ 2 * s (j + 1) := fun j => by
    have h1 := rt0 j; have h2 := rt0 (j + 1)
    have a1 : 0 < rt j + (long α j : ℝ) * g w := by positivity
    have a2 : 0 < rt (j + 1) + (long α (j + 1) : ℝ) * g w := by positivity
    change (rt j + (long α j : ℝ) * g w)⁻¹ ≤ 2 * (rt (j + 1) + (long α (j + 1) : ℝ) * g w)⁻¹
    rw [← div_eq_mul_inv, inv_eq_one_div, div_le_div_iff₀ a1 a2]
    have h3 := rts j
    have h4 : (long α (j + 1) : ℝ) = 2 * long α j := by rw [long_succ]; push_cast; ring
    rw [h4]; linarith
  have fi : ∀ j, fine (δ w) q (C * (1 + ‖w‖²) ^ 2) R rt s j ≤ Υ w * s j := fun j => by
    have g1 := La0 w; have g2 := Q0 w
    cases j with
    | zero =>
      have h1 : 1 ≤ 2 * M * s 0 := by
        have h3 : rt 0 ≤ M := by
          have h2 : rt 0 ^ 2 = M := Real.sq_sqrt (by linarith)
          have := rt1 0; nlinarith
        have h4 := rt0 0
        have h5 : M * g w ≤ M * 1 := by gcongr; exact T.one w
        simp only [hs, small]
        rw [← div_eq_mul_inv, le_div_iff₀ (add_pos_of_pos_of_nonneg h4 (by positivity))]
        change 1 * (rt 0 + M * g w) ≤ _
        linarith
      have s1 := s0 0
      calc _ = δ w * 1 := by simp [fine]
        _ ≤ δ w * (2 * M * s 0) := by gcongr
        _ ≤ _ := by
          simp only [hΥ]
          have : 0 ≤ 2 * (Q w * (2 + (R + 2) * Λ w)) * s 0 := by positivity
          nlinarith
    | succ j =>
      have s1 := s0 j; have s2 := s0 (j + 1)
      have c1 := coarse_nn dw q0 j
      have r2 := rt0 j
      have h5 : 0 ≤ 2 * M * δ w * s (j + 1) := by positivity
      calc _ ≤ Q w * (2 + (R + 2) * Λ w) * (2 * s (j + 1)) := by
            simp only [fine]
            have := co j; have := ss j
            gcongr
        _ ≤ _ := by simp only [hΥ]; linarith
  refine sum_le_sum fun j _ => ?_
  have s1 := s0 j
  have h1 := fi j
  have h2 := co j
  have N0 : (0 : ℝ) ≤ long α j := Nat.cast_nonneg _
  calc _ ≤ (long α j : ℝ) * (K * (Υ w * s j) + (2 + R * Λ w) * s j) := by gcongr
    _ = _ := by ring

/-- How many episodes the first `i` stages have. -/
def upto (α : Type*) [Fintype α] (i : ℕ) : ℕ := ∑ j ∈ range i, long α j

lemma upto_le (i : ℕ) : upto α (i + 1) ≤ 2 * long α i := by
  induction i with
  | zero => simp only [upto, zero_add, sum_range_one]; omega
  | succ i ih => rw [upto, sum_range_succ, ← upto, long_succ]; omega

lemma upto_ge (i : ℕ) : i ≤ upto α i := by
  induction i with
  | zero => simp
  | succ i ih => rw [upto, sum_range_succ, ← upto]; have := long_pos (α := α) i; omega

/-- **The stages in the sum by episodes.** -/
lemma by_stages (hg : ∀ w, 0 ≤ g w) (g1 : ∀ w, g w ≤ 1) (w : k → ℝ) : ∀ i, ∑ j ∈ range (i + 1), (long α j : ℝ) * small α g j w ≤ 2 * long α 0 * (1 / (√(0 + 1 : ℝ) + (0 + 1) * g w)) + 4 * ∑ n ∈ range (upto α i), 1 / (√(n + 1 : ℝ) + (n + 1) * g w) := by
  have gw := hg w
  have g2 := g1 w
  intro i
  induction i with
  | zero =>
    have h1 := small_one (α := α) hg 0 w
    have h2 : 1 / 2 ≤ 1 / (√(0 + 1 : ℝ) + (0 + 1) * g w) := by rw [zero_add, Real.sqrt_one, one_mul]; exact one_div_le_one_div_of_le (by linarith) (by linarith)
    have h3 : (0 : ℝ) ≤ long α 0 := Nat.cast_nonneg _
    simp only [zero_add, sum_range_one, upto, range_zero, sum_empty, mul_zero, add_zero] at h2 ⊢
    nlinarith
  | succ i ih =>
    rw [sum_range_succ, show upto α (i + 1) = upto α i + long α i by rw [upto, sum_range_succ, ← upto], sum_range_add _ (upto α i) (long α i), mul_add, ← add_assoc]
    refine add_le_add ih ?_
    have N1 : (1 : ℝ) ≤ long α i := by exact_mod_cast long_pos (α := α) i
    have h1 : ∀ x ∈ range (long α i), small α g (i + 1) w ≤ 1 / (√((upto α i + x : ℕ) + 1 : ℝ) + ((upto α i + x : ℕ) + 1) * g w) := fun x hx => by
      have h2 : upto α i + x + 1 ≤ long α (i + 1) := by
        have := upto_le (α := α) i
        rw [upto, sum_range_succ, ← upto] at this
        rw [long_succ]; have := mem_range.1 hx; omega
      have h3 : ((upto α i + x : ℕ) + 1 : ℝ) ≤ long α (i + 1) := by exact_mod_cast h2
      have h4 : (0 : ℝ) < (upto α i + x : ℕ) + 1 := by positivity
      rw [small, ← one_div]
      refine one_div_le_one_div_of_le (by positivity) ?_
      gcongr
    have h5 := sum_le_sum h1
    rw [sum_const, card_range, nsmul_eq_mul] at h5
    have h6 : (long α (i + 1) : ℝ) = 2 * long α i := by rw [long_succ]; push_cast; ring
    have h7 : 0 < small α g (i + 1) w := small_pos hg _ _
    have h8 : 0 ≤ (long α i : ℝ) * small α g (i + 1) w := by positivity
    rw [h6]; linarith
end Sums


/-! ### The life -/

section Lives
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Nonempty α] [Fintype O] [MeasurableSpace H] {L : ℕ} {Y : ℝ}

/-- **What is held**: the clock (the stage, and the acts left in it), the sum that is being written, and the mean that stands. -/
abbrev Held (k : Type*) := ℕ × ℕ × (k → ℝ) × (k → ℝ)

/-- With no act left the stage closes: the next mean stands, the sum is nought. -/
noncomputable def closed (E : Linear k α O) (L : ℕ) (g : (k → ℝ) → ℝ) (e r : ℕ) (b m : k → ℝ) : Held k :=
  if r = 0 then (e + 1, long α (e + 1) * L, 0, after E L g e m b) else (e, r, b, m)
/-- An act with the key `z` was paid `y`. -/
noncomputable def write (E : Linear k α O) (L : ℕ) (g : (k → ℝ) → ℝ) (s : Held k) (z : k → ℝ) (y : ℝ) : Held k := closed E L g s.1 (s.2.1 - 1) (s.2.2.1 + y • z) s.2.2.2
/-- The start. -/
def begins (α : Type*) [Fintype α] (L : ℕ) (e : ℕ) (m : k → ℝ) : Held k := (e, long α e * L, 0, m)
/-- **The agent**: a function of the mean and the clock. -/
noncomputable def lives (E : Linear k α O) (L : ℕ) (g : (k → ℝ) → ℝ) (s : Held k) : α → ℝ := ways E L g s.1 s.2.2.2 (s.2.1 / L - 1)

variable {E : Linear k α O} {g : (k → ℝ) → ℝ}

lemma ways_meas (hg : Measurable g) (e i) : Measurable fun m => ways E L g e m i := by
  have h1 : Measurable fun m => E.best L m := meas_mulVec measurable_const ((meas_mulVec measurable_const measurable_id).sub_const _)
  have h2 : Measurable fun m => √(small α g e m) := ((hg.const_mul _).const_add _).inv.sqrt
  exact h1.add (h2.smul_const _)

lemma claim_meas (hg : Measurable g) (e) : Measurable fun m => claim E L g e m := by
  have h : ∀ i o l, Measurable fun m => (E.body L).key l (ways E L g e m i) o := fun i o l => ((E.body L).mkey l o).comp (ways_meas hg e i)
  refine Measurable.of_eval fun a => Measurable.of_eval fun b => ?_
  simp only [claim, tells, Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun o _ => (Finset.measurable_sum _ fun l _ => ((measurable_pi_apply a).comp (h i o l)).mul ((measurable_pi_apply b).comp (h i o l))).const_mul _

lemma after_meas (hg : Measurable g) (e) : Measurable fun p : (k → ℝ) × (k → ℝ) => after E L g e p.2 p.1 := meas_mulVec (meas_inv ((claim_meas hg e).comp measurable_snd)) measurable_fst

lemma closed_meas (hg : Measurable g) (e r) : Measurable fun p : (k → ℝ) × (k → ℝ) => closed E L g e r p.1 p.2 := by
  unfold closed
  split_ifs
  · exact measurable_const.prodMk (measurable_const.prodMk (measurable_const.prodMk (after_meas hg e)))
  · exact measurable_const.prodMk (measurable_const.prodMk (measurable_fst.prodMk measurable_snd))

lemma write_meas (hg : Measurable g) : Measurable fun p : Held k × (k → ℝ) × ℝ => write E L g p.1 p.2.1 p.2.2 := by
  have h : Measurable fun q : ℕ × ℕ × (k → ℝ) × (k → ℝ) => closed E L g q.1 (q.2.1 - 1) q.2.2.1 q.2.2.2 :=
    measurable_from_prod_countable_right fun e => measurable_from_prod_countable_right fun r => closed_meas hg e (r - 1)
  have h2 : Measurable fun p : Held k × (k → ℝ) × ℝ => (p.1.1, p.1.2.1, p.1.2.2.1 + p.2.2 • p.2.1, p.1.2.2.2) :=
    measurable_fst.fst.prodMk (measurable_fst.snd.fst.prodMk ((measurable_fst.snd.snd.fst.add (measurable_snd.snd.smul measurable_snd.fst)).prodMk measurable_fst.snd.snd.snd))
  exact h.comp h2

lemma lives_meas (hg : Measurable g) : Measurable (lives E L g) :=
  measurable_from_prod_countable_right fun e => measurable_from_prod_countable_right fun r => (ways_meas hg e (r / L - 1)).comp measurable_snd

/-- A record that holds, beside any other, what the agent holds. -/
noncomputable def beside (M : Mind k H Y) (E : Linear k α O) (L : ℕ) (hg : Measurable g) : Mind k (H × Held k) Y where
  C p := M.C p.1
  mean p := M.mean p.1
  nx p z y := (M.nx p.1 z y, write E L g p.2 z y)
  pos p := M.pos p.1
  mC := M.mC.comp measurable_fst
  mmean := M.mmean.comp measurable_fst
  mnx := (M.mnx.comp (measurable_fst.fst.prodMk measurable_snd)).prodMk ((write_meas hg).comp (measurable_fst.snd.prodMk measurable_snd))
  C_nx p := M.C_nx p.1
  mean_nx p := M.mean_nx p.1

variable {M : Mind k H Y}

lemma tell_le {U H : Type*} [MeasurableSpace U] [MeasurableSpace H] {B : Body k U O L} {M : Mind k H Y} {f f' : (k → ℝ) → H → ℝ≥0∞} (h : ∀ w x, f w x ≤ f' w x) (u o) : ∀ l w x, B.tell M f u o l w x ≤ B.tell M f' u o l w x
  | 0, _, _ => h _ _
  | l + 1, w, _ => lintegral_mono fun _ => mul_le_mul_right (tell_le h u o l w _) _

/-- One way for all times: a longer life loses no less. -/
lemma longer {U H : Type*} [MeasurableSpace U] [MeasurableSpace H] {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} (σ : H → U) {n n' : ℕ} (hn : n ≤ n') (w x) : B.lose M top (fun _ => σ) n w x ≤ B.lose M top (fun _ => σ) n' w x := by
  have one : ∀ n w x, B.lose M top (fun _ => σ) n w x ≤ B.lose M top (fun _ => σ) (n + 1) w x := by
    intro n
    induction n with
    | zero => exact fun _ _ => zero_le
    | succ n ih =>
      intro w x
      rw [Body.lose, Body.lose]
      gcongr with o
      exact tell_le ih _ _ _ _ _
  induction hn with
  | refl => exact le_rfl
  | step _ ih => exact ih.trans (one _ _ _)

/-- The life of the agent is the stages, one after the other. -/
lemma life_stage (hg : Measurable g) (hL : 0 < L) (w : k → ℝ) (e n : ℕ) (m : k → ℝ) (F : (k → ℝ) → ℝ≥0∞)
    (hF : ∀ h m', (E.body L).lose (beside M E L hg) (E.peak L) (fun _ p => lives E L g p.2) n w (h, begins α L (e + 1) m') ≤ F m') : ∀ j b h,
    (E.body L).lose (beside M E L hg) (E.peak L) (fun _ p => lives E L g p.2) (j + n) w (h, closed E L g e (j * L) b m) ≤
      written E Y L w (ways E L g e m) (fun i => gives E L w (ways E L g e m i)) (fun b => F (after E L g e m b)) j b := by
  intro j
  induction j with
  | zero => intro b h; rw [zero_mul, zero_add, closed, ite_eq_left rfl]; exact hF _ _
  | succ j ih =>
    intro b h
    have ne : ∀ l, l + 1 ≠ 0 := fun l => Nat.succ_ne_zero l
    have acting : ∀ (u : α → ℝ) o l b h, (E.body L).tell (beside M E L hg) ((E.body L).lose (beside M E L hg) (E.peak L) (fun _ p => lives E L g p.2) (j + n)) u o l w (h, closed E L g e (j * L + l) b m) ≤
        acts Y w (fun l => (E.body L).key l u o) (written E Y L w (ways E L g e m) (fun i => gives E L w (ways E L g e m i)) (fun b => F (after E L g e m b)) j) l b := by
      intro u o l
      induction l with
      | zero => intro b h; exact ih b h
      | succ l il =>
        intro b h
        rw [Body.tell, acts]
        refine lintegral_mono fun y => mul_le_mul_right ?_ _
        have e1 : (beside M E L hg).nx (h, closed E L g e (j * L + (l + 1)) b m) ((E.body L).key l u o) y = (M.nx h ((E.body L).key l u o) y, closed E L g e (j * L + l) (b + y • (E.body L).key l u o) m) := by
          change (M.nx h _ y, write E L g (closed E L g e (j * L + (l + 1)) b m) _ y) = _
          rw [closed, ite_eq_right (by omega)]; rfl
        rw [e1]
        exact il _ _
    have pos : (j + 1) * L ≠ 0 := Nat.mul_ne_zero (ne j) hL.ne'
    have way : lives E L g (closed E L g e ((j + 1) * L) b m) = ways E L g e m j := by
      rw [closed, ite_eq_right pos, lives]
      simp only [Nat.mul_div_cancel _ hL, Nat.add_sub_cancel]
    rw [show j + 1 + n = (j + n) + 1 by ring, Body.lose, written]
    simp only [way]
    refine add_le_add le_rfl (sum_le_sum fun o _ => mul_le_mul_right ?_ _)
    have := acting (ways E L g e m j) o L b h
    rwa [← Nat.succ_mul] at this

lemma life_stages (hg : Measurable g) (hL : 0 < L) (w : k → ℝ) : ∀ i e h m, (E.body L).lose (beside M E L hg) (E.peak L) (fun _ p => lives E L g p.2) (∑ j ∈ range i, long α (e + j)) w (h, begins α L e m) ≤ go E Y L g w i e (fun _ => 0) m := by
  intro i
  induction i with
  | zero => intro e h m; exact le_rfl
  | succ i ih =>
    intro e h m
    have h1 : ∑ j ∈ range (i + 1), long α (e + j) = long α e + ∑ j ∈ range i, long α (e + 1 + j) := by
      rw [sum_range_succ', add_comm, add_zero]
      congr 1; exact Finset.sum_congr rfl fun j _ => by rw [show e + (j + 1) = e + 1 + j by ring]
    have h2 : begins α L e m = closed E L g e (long α e * L) 0 m := by
      rw [closed, ite_eq_right (Nat.mul_ne_zero (by have := long_pos (α := α) e; omega) hL.ne')]; rfl
    rw [h1, h2, go, step]
    exact life_stage hg hL w e _ m _ (fun h m' => ih (e + 1) h m') (long α e) 0 h

/-- **THE THEOREM.** Any linear body with any kicks, any world `w`, any length `N`, any mean to start from. `g`: what the best list for `w` tells at least along every direction; it moves with `w` no faster than `near`. The acts sway what is paid along every direction (`hb`). -/
theorem by_mean (hY : 0 < Y) {β R : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) (T : Tells E Y L g) (hL : 0 < L) (hR : 0 ≤ R) (near : ∀ m w, g w ≤ 2 * g m + R * ‖m - w‖²) (m₀ : k → ℝ) :
    ∃ A : (k → ℝ) → ℝ, (∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∀ w, A w ≤ C * Real.exp (ε * (w ⬝ᵥ w))) ∧ (∀ w, 0 ≤ A w) ∧
      ∀ {H : Type u} [MeasurableSpace H] (M : Mind k H Y) (h : H) (w : k → ℝ) (N : ℕ),
        (E.body L).lose (beside M E L T.meas) (E.peak L) (fun _ p => lives E L g p.2) N w (h, begins α L 0 m₀) ≤ ENNReal.ofReal (A w * ∑ n ∈ range N, 1 / (√(n + 1 : ℝ) + (n + 1) * g w)) := by
  obtain ⟨A, tA, A0, hA⟩ := stages (E := E) hY hβ hb T hL hR near m₀
  have M0 : (0 : ℝ) ≤ long α 0 := Nat.cast_nonneg _
  refine ⟨fun w => A w * (2 * long α 0 + 4), tA.mul (Tame.const _) fun _ => by positivity, fun w => by have := A0 w; positivity, fun {H} _ M h w N => ?_⟩
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · exact zero_le
  -- the stage in which the life ends
  have ex : ∃ i, N ≤ upto α i := ⟨N, upto_ge N⟩
  classical
  obtain ⟨i, hi⟩ : ∃ i, Nat.find ex = i + 1 := Nat.exists_eq_succ_of_ne_zero fun h0 => by
    have := Nat.find_spec ex; rw [h0] at this; simp [upto] at this; omega
  have up : N ≤ upto α (i + 1) := hi ▸ Nat.find_spec ex
  have lo : upto α i ≤ N := (not_le.1 (Nat.find_min ex (by omega : i < Nat.find ex))).le
  have h1 := life_stages (M := M) (E := E) T.meas hL w (i + 1) 0 h m₀
  simp only [zero_add] at h1
  refine (longer (fun p : H × Held k => lives E L g p.2) up w _).trans (h1.trans ((hA w (i + 1)).trans (ENNReal.ofReal_le_ofReal ?_)))
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ((by_stages T.nn T.one w i).trans ?_) (A0 w)
  have gw := T.nn w
  set f : ℕ → ℝ := fun n => 1 / (√(n + 1 : ℝ) + (n + 1) * g w) with hf
  have f0 : ∀ n, 0 ≤ f n := fun n => by positivity
  have h2 : 1 / (√(0 + 1 : ℝ) + (0 + 1) * g w) ≤ ∑ n ∈ range N, f n := by
    have := single_le_sum (f := f) (fun n _ => f0 n) (mem_range.2 hN)
    simpa [hf] using this
  have h3 : ∑ n ∈ range (upto α i), f n ≤ ∑ n ∈ range N, f n := sum_le_sum_of_subset_of_nonneg (range_mono lo) fun n _ _ => f0 n
  have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : (0 : ℝ) ≤ 2 * long α 0)
  linarith
end Lives

end DoubtByMean
end Bamdp

#print axioms Bamdp.DoubtByMean.by_mean
