import BamdpByDone

/-!
# Price what a way tells by the episodes DONE, where moves go by chance

The body in episodes and the exact normal belief of `PricedEpisodes`; what the moves do is known, but the course of an episode comes by chance, and that chance may hang on the way. A way is held through an episode, and may answer what is felt in it. No draws, no imagined worlds. All losses are in the mean over the belief at the start, `V` for the agent here, `V'` for any other that acts on its record.

**In short.** After `m` episodes live the way that has the least of: what it gives away by the mean, and `m + 1` times the doubt that is left after it, in the mean over its courses (`count_done`, `left_open`). The agent isn't told how long it lives. In every body where more can always be asked on top of any way (`Asks`) it is within `5 (κ + 2) (1 + 4 c (1 + log N) (κ + 2) / q)` of any agent, from any belief and mean, for every `N`, nothing beside (`by_done`). `q` is the least chance, by any way, that an episode tells anything. There is such an agent, that can be measured (`there_is`, `there_is_smooth`).

**1. The price in the mean** (`PaidMean`, `near_bayes_mean`).
* `Paid` in `LeastPlan` is asked of each life, and a push that doubles or comes to nothing by a coin meets it with no agent (`coin_none` in `review/untilwrong/UntilWrongLeastPlan.lean`). Here the two agents are set side by side in one world and their courses are DRAWN TOGETHER, episode by episode, in any way that leaves each its own chance. What the other is told beyond `b` times the agent's telling is paid in the mean over the courses, by the falls the agent meets later.
* If the chance of the course isn't in hand, both meet the same course (`paid_shared`).
* It carries two things at a small cost. A slack, at any record, that adds up to `θ` times what the agent itself doesn't know: a factor `(b + θ) / 4`. And courses in which nothing is asked of the telling, if all the agent will not know after them is within `μ` times what the OTHER loses: a factor `1 + μ`. No body here uses either.

**2. Where independence is used.**
* `tell_pair`: given the world and the two courses, the answers of the two agents are independent. The courses are not: they are drawn together on purpose.
* `price_held`, `met_life`: the next course is drawn when the record is fixed, and with it every telling of the episodes gone by. So one and the same telling is priced over all the next courses, and the mean over them is what the agent's own test bounds.
* The course of the episode at hand drives both what is known after it and what the other is told in it. There independence fails. So `Asks` wants one telling `D` for all courses; what still hangs on the two courses (`X o o'`) is priced for each pair by itself. In a kicked chain this is where `1 / p` comes in.

**3. What is asked of the course** (`Askable`).
* The doubt is convex, so its mean over the course is above the doubt at the mean telling; a bound on the mean telling is not enough. The weakest that serves is asked: a way that costs no more than `t e` beside `u₀`, and leaves no more doubt IN THE MEAN than `u₀` with `t Z` on top. It is enough that the chances stay and that in every course that tells, at least `t Z` more is told: all bodies here do that. A spread bounded beside what is known isn't used.
* An episode that tells nothing is let pass, at `1 / q`: it leaves the falls as they were.

**4. Bodies.**
* `lost_asks`: take any body of the class, and let an episode come to nothing by a chance of `1 - a`, else each act count `1 / a` times. It is in the class with the same `c`, and `q a` for `q`.
* `coin_done`: so the push with the coin: `15 (1 + 24 (1 + log N))`.
* `kicked_asks`, `kicked_done`: a chain of `S` moves in `d` directions with kicks from a few whole courses, none rarer than `p`: `2 (d · courses + 1) ≤ S`, so fewer than `log₂ S` free coins an episode. For any number of courses see `any_courses` in `review/untilwrong/UntilWrongByDoneChance.lean`, for the loss itself and not beside another agent. The ways are any space of feedbacks with the blind ones in it, as all that answer the kicks felt so far (`felt`). `c` is a number times `(d · courses + 1)² / p`, and more where a stance moves the chances for a small toll (`G`, `χ`). `1 / p` is at least the number of courses, so it is their cube or more. Where the chances can't be moved it doesn't hang on `S`, as `4 S²` in `ByDone` does; else `χ` is a sum over all acts: the stray is a slow pattern over the acts (`unseen_slow`).
* The chance may hang on the way: a stance moves the chances for a toll in proportion (`fair`). `gusts_done`: an agent that may pay to be shaken more often.

What it does not say.
* A chance that turns with the way and has no toll of first order isn't covered: near the best way the loss goes by the square, and the chance by the first order. It isn't known whether the agent is near there; no body is shown where it fails.
* A kicked chain needs at least twice as many acts as directions times courses, and two more, and finitely many courses: kicks from a density are out. The kicks lead the same way in the mean by any stance.
* Kicks are ADDED. Slips by which one move fails, or counts by its size, are not covered; only an episode lost as a whole is.
* The course is known when the episode is over, and what each course does is known at the start. Nothing on moves that have to be learned.
* The others choose among the same ways, and hold them through an episode.
* `κ` stays, as in `LeastPlan`: bounded acts, finitely many ways and corners are out. Pay is linear in the keys, the chance of an answer normal and of known size.
* Neither `log N` nor `1 / q` nor `1 / p` is known to be needed; in a bound on the loss itself `log N` and `1 / p` aren't (`mean_direct`, `any_courses`, same review). That the log goes where the least loss grows (`no_log` in `ByDone`) isn't shown here.
* Not how the best by that price is computed. The numbers are large. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace ByDoneChance
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone
local notation "sure" => PricedEpisodes.doubt
/-! ### Two agents that meet the same chance -/

section Pair
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ lam s : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {σ σ' : ℕ → H → U}

/-- What the telling `X` is worth by the falls met. -/
noncomputable def met (M : Mind k H Y) (g : ι → k → ℝ) (X : Matrix k k ℝ) : ℕ → (k → ℝ) → H → ℝ≥0∞ := fun _ _ h => ENNReal.ofReal (fall g (M.C h)⁻¹ * X).trace

/-- What isn't known, at each episode. -/
noncomputable def dark (M : Mind k H Y) (g : ι → k → ℝ) : ℕ → (k → ℝ) → H → ℝ≥0∞ := fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)

/-- **Its own price is paid, in the mean over the course.** At a record `h` with `n` episodes left after this one the agent lives `σ n h`. Whatever way `u'` another lives in that episode, the two courses can be thought of as drawn together, by some joint chance `J + K` that leaves each the chance it has.
* Where they are drawn by `J`, the other's course tells no more than `b` times the agent's and `X`. `X`, by the falls that the agent meets LATER, in the mean over the courses and all that comes, is worth no more than `λ` times what the two ways lose, and a slack.
* Where they are drawn by `K` nothing is asked of what is told. All that the agent will not know after such a course is no more than `μ` times what the OTHER way loses. -/
def PaidMean (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (b lam μ : ℝ) (sl : ℕ → (k → ℝ) → H → ℝ≥0∞) (σ : ℕ → H → U) (N : ℕ) : Prop :=
  ∀ n < N, ∀ w h u', ∃ (J K : O → O → ℝ) (X : O → O → Matrix k k ℝ), (∀ o o', 0 ≤ J o o') ∧ (∀ o o', 0 ≤ K o o') ∧
    (∀ o, ∑ o', (J o o' + K o o') = B.p (σ n h) o) ∧ (∀ o', ∑ o, (J o o' + K o o') = B.p u' o') ∧
    (∀ o o', Under (B.told Y L u' o') (b • B.told Y L (σ n h) o + X o o')) ∧
    ∑ o, ∑ o', ENNReal.ofReal (J o o') * B.tell M (count B M (met M g (X o o')) σ n) (σ n h) o L w h ≤ ENNReal.ofReal (lam * (4 * (top w - B.pay w (σ n h)) + 2 * (top w - B.pay w u'))) + sl n w h ∧
    ∑ o, ∑ o', ENNReal.ofReal (K o o') * B.tell M (count B M (dark M g) σ n) (σ n h) o L w h ≤ ENNReal.ofReal (μ * (top w - B.pay w u'))

lemma met_meas (X : Matrix k k ℝ) (n) : Measurable fun p : (k → ℝ) × H => met M g X n p.1 p.2 := by
  simp only [met, fall_asks]
  have mi : Measurable fun h => ((M.C h)⁻¹)⁻¹ := meas_inv (meas_inv M.mC)
  have m1 : ∀ l, Measurable fun h => ((M.C h)⁻¹)⁻¹ *ᵥ g l := fun l => meas_mulVec mi measurable_const
  exact ((Finset.measurable_sum _ fun l _ => meas_dot (m1 l) (meas_mulVec measurable_const (m1 l))).const_mul _).ennreal_ofReal.comp measurable_snd

lemma count_up {f f' : ℕ → (k → ℝ) → H → ℝ≥0∞} (hf : ∀ m w h, f m w h ≤ f' m w h) (n) : ∀ w h, count B M f σ n w h ≤ count B M f' σ n w h := by
  induction n with
  | zero => exact fun _ _ => le_rfl
  | succ n ih => exact fun w h => add_le_add (hf n w h) (sum_le_sum fun o _ => mul_le_mul_right (tell_goes B M _ o L w h fun h' _ => ih w h') _)

lemma met_add (hσ : ∀ n, Measurable (σ n)) (X Z : Matrix k k ℝ) (n w h) : count B M (met M g (X + Z)) σ n w h ≤ count B M (met M g X) σ n w h + count B M (met M g Z) σ n w h := by
  refine (count_up (f' := fun m w h => met M g X m w h + met M g Z m w h) (fun m w h => ?_) n w h).trans (le_of_eq ?_)
  · simp only [met, mul_add, trace_add]; exact ENNReal.ofReal_add_le
  · rw [count_add B M (fun n => met_meas X n) hσ]

lemma dark_meas (n) : Measurable fun p : (k → ℝ) × H => dark M g n p.1 p.2 := (doubt_meas.comp measurable_snd).ennreal_ofReal

/-- Two records, a course each: what holds between all the records they may come to, holds in the mean of each. Here the answers of the two are independent. -/
lemma tell_pair (hY : 0 < Y) {a G b : (k → ℝ) → H → ℝ≥0∞} (w) (u u' : U) (o o') (h h' : H) (hp : ∀ h₁ h₂, Goes B M u o L h h₁ → Goes B M u' o' L h' h₂ → a w h₁ ≤ G w h₂ + b w h₁) :
    B.tell M a u o L w h ≤ B.tell M G u' o' L w h' + B.tell M b u o L w h := by
  have h1 : ∀ h₂, Goes B M u' o' L h' h₂ → B.tell M a u o L w h ≤ G w h₂ + B.tell M b u o L w h := fun h₂ g₂ => by
    have := tell_goes B M u o L (f := a) (g := fun w' h₁ => b w' h₁ + G w h₂) w h fun h₁ g₁ => by rw [add_comm]; exact hp h₁ h₂ g₁ g₂
    rw [B.tell_add M hY (fun _ => G w h₂)] at this; rwa [add_comm]
  have h2 := tell_goes B M u' o' L (f := fun _ _ => B.tell M a u o L w h) (g := fun w' h₂ => G w' h₂ + B.tell M b u o L w h) w h' h1
  rwa [tell_same B M hY, B.tell_add M hY (fun _ => B.tell M b u o L w h)] at h2

lemma drawn {r : O → ℝ} {J K : O → O → ℝ} (J0 : ∀ o o', 0 ≤ J o o') (K0 : ∀ o o', 0 ≤ K o o') (h : ∀ o, ∑ o', (J o o' + K o o') = r o) (f : O → ℝ≥0∞) :
    ∑ o, ENNReal.ofReal (r o) * f o = ∑ o, ∑ o', ENNReal.ofReal (J o o') * f o + ∑ o, ∑ o', ENNReal.ofReal (K o o') * f o := by
  rw [← sum_add_distrib]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [← h, ENNReal.ofReal_sum_of_nonneg fun o' _ => add_nonneg (J0 o o') (K0 o o'), sum_mul, ← sum_add_distrib]
  exact Finset.sum_congr rfl fun o' _ => by rw [ENNReal.ofReal_add (J0 o o') (K0 o o'), add_mul]

/-- **The two agents side by side**, in one world, with their courses drawn together. `X`: by how much the other may be ahead, beside `b` times what the agent knows. -/
lemma pair {b μ : ℝ} {sl : ℕ → (k → ℝ) → H → ℝ≥0∞} (R : Bends B top g κ) (hY : 0 < Y) (hl : 0 ≤ lam) (hb : 0 ≤ b) (hμ : 0 ≤ μ) (_hs : 0 ≤ s) (hs1 : 0 ≤ 2 * s - b * s ^ 2) (hσ : ∀ n, Measurable (σ n)) (hsl : ∀ n, Measurable fun p : (k → ℝ) × H => sl n p.1 p.2)
    (hp : PaidMean B M top g b lam μ sl σ N) (w : k → ℝ) (n) : n ≤ N → ∀ (h h' : H) (X : Matrix k k ℝ), Under (M.C h')⁻¹ (b • (M.C h)⁻¹ + X) →
    ENNReal.ofReal (2 * s - b * s ^ 2) * count B M (dark M g) σ n w h ≤ count B M (owes B M top g (2 * lam * s ^ 2 + 2 * s * μ) σ') σ' n w h' + ENNReal.ofReal (s ^ 2) * count B M (met M g X) σ n w h + ENNReal.ofReal (4 * lam * s ^ 2) * count B M (fun m w h => ENNReal.ofReal (top w - B.pay w (σ m h))) σ n w h + ENNReal.ofReal (s ^ 2) * count B M sl σ n w h := by
  have mc : ∀ n : ℕ, Measurable fun p : (k → ℝ) × H => dark M g n p.1 p.2 := dark_meas
  have ml := loss_meas (B := B) R hσ
  induction n with
  | zero => intro _ h h' X _; simp [count]
  | succ n ih =>
    intro hn h h' X hX
    set u := σ n h with hu
    set u' := σ' n h' with hu'
    set S := ENNReal.ofReal (2 * s - b * s ^ 2) with hS
    set s2 := ENNReal.ofReal (s ^ 2) with hs2
    set l := ENNReal.ofReal (4 * lam * s ^ 2) with hl2
    set cs := count B M (dark M g) σ n with hcs
    set cl := count B M (fun m w h => ENNReal.ofReal (top w - B.pay w (σ m h))) σ n with hcl
    set ck := count B M sl σ n with hck
    set G := count B M (owes B M top g (2 * lam * s ^ 2 + 2 * s * μ) σ') σ' n with hG
    obtain ⟨J, K, X', J0, K0, c1, c2, near, p1, p2⟩ := hp n (by omega) w h u'
    rw [← hu] at c1 near p1 p2
    have mX : ∀ X : Matrix k k ℝ, Measurable fun p : (k → ℝ) × H => count B M (met M g X) σ n p.1 p.2 := fun X => count_meas B M (fun n => met_meas X n) hσ n
    have h1 : ∀ o o', S * B.tell M cs u o L w h ≤ B.tell M G u' o' L w h' + (s2 * (B.tell M (count B M (met M g X) σ n) u o L w h + B.tell M (count B M (met M g (X' o o')) σ n) u o L w h) + l * B.tell M cl u o L w h + s2 * B.tell M ck u o L w h) := fun o o' => by
      have h2 := tell_pair (B := B) (M := M) hY (a := fun w h => S * cs w h) (G := G) (b := fun v h => (s2 * (count B M (met M g X) σ n v h + count B M (met M g (X' o o')) σ n v h) + l * cl v h) + s2 * ck v h) w u u' o o' h h' fun h₁ h₂ g₁ g₂ => by
        refine (ih (by omega) h₁ h₂ (X + X' o o') fun y => ?_).trans ?_
        · have := near o o' y
          have := hX y
          rw [goes_told B M hY _ _ _ _ _ g₁, goes_told B M hY _ _ _ _ _ g₂]
          simp only [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul, smul_add] at *
          linarith
        · rw [add_assoc, add_assoc, ← add_assoc (ENNReal.ofReal _ * _) (l * _)]
          exact add_le_add le_rfl (add_le_add (add_le_add (mul_le_mul_right (met_add hσ _ _ _ _ _) _) le_rfl) le_rfl)
      have a1 := (mX X).add (mX (X' o o'))
      rw [B.tell_mul M (count_meas B M mc hσ n), tell_both B M ((a1.const_mul s2).add ((count_meas B M ml hσ n).const_mul l)), tell_both B M (a1.const_mul s2), B.tell_mul M a1, tell_both B M (mX X), B.tell_mul M (count_meas B M ml hσ n), B.tell_mul M (count_meas B M hsl hσ n)] at h2
      exact h2
    -- the course of each comes by its own chance
    have h2 : S * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M cs u o L w h ≤ ∑ o, ENNReal.ofReal (B.p u' o) * B.tell M G u' o L w h' + s2 * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (count B M (met M g X) σ n) u o L w h + s2 * (ENNReal.ofReal (lam * (4 * (top w - B.pay w u) + 2 * (top w - B.pay w u'))) + sl n w h) +
        l * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M cl u o L w h + s2 * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M ck u o L w h + S * ENNReal.ofReal (μ * (top w - B.pay w u')) := by
      have eG : ∑ o, ENNReal.ofReal (B.p u' o) * B.tell M G u' o L w h' = ∑ o, ∑ o', ENNReal.ofReal (J o o') * B.tell M G u' o' L w h' + ∑ o, ∑ o', ENNReal.ofReal (K o o') * B.tell M G u' o' L w h' := by
        rw [drawn (J := fun o o' => J o' o) (K := fun o o' => K o' o) (fun _ _ => J0 _ _) (fun _ _ => K0 _ _) c2, sum_comm, sum_comm (f := fun o o' => ENNReal.ofReal (K o' o) * _)]
      rw [drawn J0 K0 c1, drawn J0 K0 c1, drawn J0 K0 c1, drawn J0 K0 c1, eG, mul_add S]
      have h3 := sum_le_sum fun o (_ : o ∈ univ) => sum_le_sum fun o' (_ : o' ∈ univ) => mul_le_mul_right (h1 o o') (ENNReal.ofReal (J o o'))
      simp only [mul_add, sum_add_distrib, mul_left_comm (ENNReal.ofReal (J _ _)), ← Finset.mul_sum] at h3
      have h4 := mul_le_mul_right p1 s2
      have h5 := mul_le_mul_right p2 S
      refine (add_le_add h3 h5).trans ?_
      refine (add_le_add (add_le_add le_rfl (add_le_add (add_le_add (add_le_add le_rfl h4) le_rfl) le_rfl)) le_rfl).trans ?_
      refine le_trans (le_add_of_nonneg_right (zero_le (a := ∑ o, ∑ o', ENNReal.ofReal (K o o') * B.tell M G u' o' L w h' + s2 * ∑ o, ∑ o', ENNReal.ofReal (K o o') * B.tell M (count B M (met M g X) σ n) u o L w h + l * ∑ o, ∑ o', ENNReal.ofReal (K o o') * B.tell M cl u o L w h + s2 * ∑ o, ∑ o', ENNReal.ofReal (K o o') * B.tell M ck u o L w h))) (le_of_eq ?_)
      ring
    -- the episode at hand
    have l0 : 0 ≤ top w - B.pay w u := sub_nonneg.2 (R.up _ _)
    have l0' : 0 ≤ top w - B.pay w u' := sub_nonneg.2 (R.up _ _)
    have b1 : 0 ≤ s ^ 2 * (lam * (4 * (top w - B.pay w u) + 2 * (top w - B.pay w u'))) := mul_nonneg (sq_nonneg s) (mul_nonneg hl (by linarith))
    have b2 : 0 ≤ (2 * s - b * s ^ 2) * (μ * (top w - B.pay w u')) := mul_nonneg hs1 (mul_nonneg hμ l0')
    have h3 : S * dark M g n w h + s2 * ENNReal.ofReal (lam * (4 * (top w - B.pay w u) + 2 * (top w - B.pay w u'))) + S * ENNReal.ofReal (μ * (top w - B.pay w u')) ≤
        owes B M top g (2 * lam * s ^ 2 + 2 * s * μ) σ' n w h' + s2 * met M g X n w h + l * ENNReal.ofReal (top w - B.pay w u) := by
      rw [owes, met, dark, hs2, hl2, hS, ← ENNReal.ofReal_mul hs1, ← ENNReal.ofReal_mul hs1, ← ENNReal.ofReal_mul (p := s ^ 2) (by positivity), ← ENNReal.ofReal_mul (p := s ^ 2) (by positivity), ← ENNReal.ofReal_mul (p := 4 * lam * s ^ 2) (by positivity),
        ← ENNReal.ofReal_add (mul_nonneg hs1 (sure_nn h)) b1, ← ENNReal.ofReal_add (add_nonneg (mul_nonneg hs1 (sure_nn h)) b1) b2]
      refine (ENNReal.ofReal_le_ofReal ?_).trans (ENNReal.ofReal_add_le.trans (add_le_add ENNReal.ofReal_add_le le_rfl))
      have q1 := scaled_line (g := g) (A := (M.C h)⁻¹) (M.pos h').inv s
      have q2 := asks_under (fall_shape (g := g) (M.C h)⁻¹) hX
      rw [mul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul, fall_self (M.pos h).inv] at q2
      rw [smul_mul_assoc, trace_smul, smul_eq_mul] at q1
      have q3 := mul_le_mul_of_nonneg_left q2 (sq_nonneg s)
      have q4 : 0 ≤ b * s ^ 2 * (μ * (top w - B.pay w u')) := mul_nonneg (by positivity) (mul_nonneg hμ l0')
      rw [← hu']; nlinarith
    simp only [count, mul_add]
    rw [← hu, ← hu']
    refine (add_le_add le_rfl h2).trans ?_
    calc _ = (S * dark M g n w h + s2 * ENNReal.ofReal (lam * (4 * (top w - B.pay w u) + 2 * (top w - B.pay w u'))) + S * ENNReal.ofReal (μ * (top w - B.pay w u'))) + (∑ o, ENNReal.ofReal (B.p u' o) * B.tell M G u' o L w h' + s2 * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (count B M (met M g X) σ n) u o L w h + l * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M cl u o L w h + s2 * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M ck u o L w h + s2 * sl n w h) := by ring
      _ ≤ _ := (add_le_add h3 le_rfl).trans (le_of_eq (by ring))

/-- **Near any agent, if the price is paid in the mean**: `near_bayes_paying` with the course by chance, and that chance as it may hang on the way. The slack may add up to `θ` times what the agent itself doesn't know. -/
theorem near_bayes_mean {b μ θ a : ℝ} {sl : ℕ → (k → ℝ) → H → ℝ≥0∞} (R : Bends B top g κ) (hY : 0 < Y) (hl : 0 ≤ lam) (hb : 4 ≤ b) (hμ : 0 ≤ μ) (hθ : 0 ≤ θ) (ha : 0 ≤ a) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) (hsl : ∀ n, Measurable fun p : (k → ℝ) × H => sl n p.1 p.2)
    (hp : PaidMean B M top g b lam μ sl σ N) {h} (hk : ∫⁻ w, M.bel h w * count B M sl σ N w h ≤ ENNReal.ofReal θ * unknown B M g σ N h) (hg : given B M top σ N h ≤ ENNReal.ofReal a * unknown B M g σ N h) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (5 * (κ + a) * (1 + lam * (κ + a)) * ((b + θ) / 4 * (1 + μ))) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have me : ∀ {f : ℕ → (k → ℝ) → H → ℝ≥0∞}, (∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2) → Measurable fun w => M.bel h w * count B M f σ N w h := fun hf => (M.bel_meas h).mul ((count_meas B M hf hσ N).comp mh)
  have m1 := me (f := dark M g) dark_meas
  have m2 : Measurable fun w => M.bel h w * B.lose M top σ N w h := (M.bel_meas h).mul ((B.lose_meas M R.mtop hσ N).comp mh)
  have m3 := me hsl
  set V := ∫⁻ w, M.bel h w * B.lose M top σ N w h
  set V' := ∫⁻ w, M.bel h w * B.lose M top σ' N w h
  have eq : unknown B M g σ N h = ∫⁻ w, M.bel h w * count B M (dark M g) σ N w h := rfl
  have fin := unknown_ne (B := B) (g := g) (σ := σ) M hY N h
  have κ0 := R.hκ
  set ρ := (b + θ) / 4 with hρ
  have ρ1 : 1 ≤ ρ := by rw [hρ]; linarith
  have key : ∀ s, 0 ≤ s → 0 ≤ 2 * s - b * s ^ 2 → ENNReal.ofReal (2 * s - b * s ^ 2) * unknown B M g σ N h ≤ ENNReal.ofReal (1 + (2 * lam * s ^ 2 + 2 * s * μ)) * V' + ENNReal.ofReal (4 * lam * s ^ 2) * V + ENNReal.ofReal (s ^ 2) * (ENNReal.ofReal θ * unknown B M g σ N h) := fun s hs hs1 => by
    refine le_trans ?_ (add_le_add (add_le_add (owes_all R hY (by positivity) hσ' N h) le_rfl) (mul_le_mul_right hk _))
    rw [eq, ← lintegral_const_mul _ m1, ← lintegral_const_mul _ m2, ← lintegral_const_mul _ m3, ← lintegral_add_right _ (m2.const_mul _), ← lintegral_add_right _ (m3.const_mul _)]
    refine lintegral_mono fun w => ?_
    rw [mul_left_comm, mul_left_comm (ENNReal.ofReal (4 * lam * s ^ 2)), mul_left_comm (ENNReal.ofReal (s ^ 2)), ← mul_add, ← mul_add]
    have h2 := pair (σ' := σ') R hY hl (by linarith) hμ hs hs1 hσ hsl hp w N le_rfl h h 0 fun y => by
      have := form_nonneg (M.pos h).inv y
      rw [add_zero, smul_mulVec, dotProduct_smul, smul_eq_mul]; nlinarith
    have e : count B M (met M g 0) σ N w h = 0 := count_none B M hY N (fun m _ w h => by simp [met]) w h
    rw [e, mul_zero, add_zero, ← lose_count] at h2
    exact mul_le_mul_right h2 _
  have h1 := settle (G := 0) (κ := κ + a) (by linarith) hl fin (V := V) (V' := ENNReal.ofReal (ρ * (1 + μ)) * V') (by
    rw [zero_add, add_comm κ a, ENNReal.ofReal_add ha (zero_le_one.trans κ0), add_mul]
    exact (lose_split R hY hσ h).trans (add_le_add hg le_rfl)) fun s hs hs1 => by
      -- the slack is taken in by a finer test
      have ρ0 : 0 < ρ := by linarith
      have s1 : s ≤ 1 / 2 := by
        by_contra hc
        push Not at hc; nlinarith
      set q := s / ρ with hq
      have q0 : 0 ≤ q := by positivity
      have eq1 : ρ * q = s := by rw [hq]; field_simp
      have q1 : q ≤ s := by nlinarith
      have e1 : ρ * (2 * q - (b + θ) * q ^ 2) = 2 * s - 4 * s ^ 2 := by rw [show b + θ = 4 * ρ by rw [hρ]; ring, ← eq1]; ring
      have n1 : 0 ≤ 2 * q - (b + θ) * q ^ 2 := nonneg_of_mul_nonneg_right (e1 ▸ hs1) ρ0
      have h2 := key q q0 (by nlinarith [mul_nonneg hθ (sq_nonneg q)])
      rw [show 2 * q - b * q ^ 2 = (2 * q - (b + θ) * q ^ 2) + q ^ 2 * θ by ring, ENNReal.ofReal_add n1 (by positivity), add_mul, ENNReal.ofReal_mul (p := q ^ 2) (by positivity), mul_assoc] at h2
      have h3 := (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.mul_ne_top ENNReal.ofReal_ne_top fin))).1 h2
      have h4 := mul_le_mul_right h3 (ENNReal.ofReal ρ)
      rw [← mul_assoc, ← ENNReal.ofReal_mul ρ0.le, e1] at h4
      refine h4.trans ?_
      rw [mul_add, ← mul_assoc, ← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul ρ0.le, ← ENNReal.ofReal_mul ρ0.le, ← ENNReal.ofReal_mul (by positivity)]
      have q2 : q ^ 2 ≤ s ^ 2 := pow_le_pow_left₀ q0 q1 2
      refine add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _) (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _)
      · have := mul_le_mul_of_nonneg_left q2 hl
        have := mul_le_mul_of_nonneg_right (q1.trans s1) hμ
        have : 0 ≤ lam * s ^ 2 * μ := by positivity
        have : 1 + (2 * lam * q ^ 2 + 2 * q * μ) ≤ (1 + 2 * lam * s ^ 2) * (1 + μ) := by nlinarith
        calc _ ≤ ρ * ((1 + 2 * lam * s ^ 2) * (1 + μ)) := mul_le_mul_of_nonneg_left this ρ0.le
          _ = _ := by ring
      · have : ρ * q ^ 2 ≤ s ^ 2 := by rw [show ρ * q ^ 2 = (ρ * q) * q by ring, eq1, sq]; exact mul_le_mul_of_nonneg_left q1 hs
        have := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ 4 * lam)
        linarith
  simp only [mul_zero, add_zero] at h1
  rwa [← mul_assoc, ← ENNReal.ofReal_mul (by positivity)] at h1

/-- **Where the course is shared.** If its chance isn't in the agent's hands, both can be thought of as meeting the same one. Then it's enough that the ways tell alike up to `Δ`, course by course, and that what ANY way `u` tells beside the best place, in the course met, is paid in the mean: up to a slack, that counts six times. -/
theorem paid_shared {sl : ℕ → (k → ℝ) → H → ℝ≥0∞} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} (R : Bends B top g κ) (hl : 0 ≤ lam) (hσ : ∀ n, Measurable (σ n)) (same : ∀ u u' o, B.p u o = B.p u' o) (near : ∀ w u u' o, Under (B.told Y L u' o) ((4 : ℝ) • B.told Y L u o + ((4 : ℝ) • Δ w u o + (2 : ℝ) • Δ w u' o)))
    (hp : ∀ n < N, ∀ w h u, ∑ o, ENNReal.ofReal (B.p (σ n h) o) * B.tell M (count B M (met M g (Δ w u o)) σ n) (σ n h) o L w h ≤ ENNReal.ofReal (lam * (top w - B.pay w u)) + sl n w h) :
    PaidMean B M top g 4 lam 0 (fun n w h => ENNReal.ofReal 6 * sl n w h) σ N := fun n hn w h u' => by
  classical
  set u := σ n h with hu
  refine ⟨fun o o' => if o = o' then B.p u o else 0, fun _ _ => 0, fun o o' => if o = o' then (4 : ℝ) • Δ w u o + (2 : ℝ) • Δ w u' o else B.told Y L u' o', fun o o' => by dsimp only; split_ifs; exacts [B.nn _ _, le_rfl], fun _ _ => le_rfl, fun o => by simp, fun o' => by simp [same u' u], fun o o' => ?_, ?_, by simp⟩
  · dsimp only
    split_ifs with e
    · subst e; exact near w u u' o
    · intro y
      have := psd_form (told_psd (Y := Y) B L u o) y
      rw [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]; linarith
  have mm : ∀ X : Matrix k k ℝ, ∀ n, Measurable fun p : (k → ℝ) × H => met M g X n p.1 p.2 := fun X n => met_meas X n
  have mX : ∀ X : Matrix k k ℝ, Measurable fun p : (k → ℝ) × H => count B M (met M g X) σ n p.1 p.2 := fun X => count_meas B M (mm X) hσ n
  have me : ∀ {c : ℝ} (_ : 0 ≤ c) (X : Matrix k k ℝ), count B M (met M g (c • X)) σ n = fun w h => ENNReal.ofReal c * count B M (met M g X) σ n w h := fun hc X => by
    rw [← count_mul B M (mm X) hσ]; congr 1; funext m w h; simp only [met, mul_smul_comm, trace_smul, smul_eq_mul, ENNReal.ofReal_mul hc]
  have h1 : ∀ o, B.tell M (count B M (met M g ((4 : ℝ) • Δ w u o + (2 : ℝ) • Δ w u' o)) σ n) u o L w h ≤ ENNReal.ofReal 4 * B.tell M (count B M (met M g (Δ w u o)) σ n) u o L w h + ENNReal.ofReal 2 * B.tell M (count B M (met M g (Δ w u' o)) σ n) u o L w h := fun o => by
    rw [← B.tell_mul M (mX _), ← B.tell_mul M (mX _), ← tell_both B M ((mX _).const_mul _)]
    refine tell_goes B M u o L w h fun h₁ _ => ?_
    refine (met_add hσ _ _ _ _ _).trans (le_of_eq ?_)
    rw [me (by norm_num), me (by norm_num)]
  have h2 : ∑ o, ∑ o', ENNReal.ofReal (if o = o' then B.p u o else 0) * B.tell M (count B M (met M g (if o = o' then (4 : ℝ) • Δ w u o + (2 : ℝ) • Δ w u' o else B.told Y L u' o')) σ n) u o L w h = ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (count B M (met M g ((4 : ℝ) • Δ w u o + (2 : ℝ) • Δ w u' o)) σ n) u o L w h :=
    Finset.sum_congr rfl fun o _ => by
      rw [sum_eq_single o fun o' _ h => by simp [Ne.symm h]] <;> simp
  rw [h2]
  refine (sum_le_sum fun o _ => mul_le_mul_right (h1 o) _).trans ?_
  simp only [mul_add, sum_add_distrib, mul_left_comm (ENNReal.ofReal (B.p u _)), ← Finset.mul_sum]
  refine (add_le_add (mul_le_mul_right (hp n hn w h u) _) (mul_le_mul_right (hp n hn w h u') _)).trans (le_of_eq ?_)
  have l0 : 0 ≤ top w - B.pay w u := sub_nonneg.2 (R.up _ _)
  have l0' : 0 ≤ top w - B.pay w u' := sub_nonneg.2 (R.up _ _)
  have b1 := mul_nonneg hl l0
  have b2 := mul_nonneg hl l0'
  rw [show lam * (4 * (top w - B.pay w u)) + lam * (2 * (top w - B.pay w u')) = 4 * (lam * (top w - B.pay w u)) + 2 * (lam * (top w - B.pay w u')) by ring, ENNReal.ofReal_add (by linarith) (by linarith), ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 4), ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2), show (6 : ℝ) = 4 + 2 by norm_num, ENNReal.ofReal_add (by norm_num) (by norm_num)]
  ring
end Pair

/-! ### The bodies, and the agent -/

section General
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c q β : ℝ}

/-- **What can be asked on top of any way.** On top of ANY way `u₀`, at any mean and for every `t > 0`, there is a way that costs no more than `t * e` beside it, in the mean over the course; and that leaves no more unknown, in the mean over the course, than `u₀` would with `t Z` told on top in the courses `T`. It is the DOUBT that is left whose mean is taken, not the telling. `β` bounds what is told for its cost. -/
def Askable (B : Body k U O L) (Y : ℝ) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (T : Finset O) (β e : ℝ) (Z : Matrix k k ℝ) : Prop :=
  0 ≤ e ∧ Z.PosSemidef ∧ Under Z ((β * e) • (1 : Matrix k k ℝ)) ∧ ∀ m u₀, ∀ t > 0, ∃ v, top m - B.pay m v ≤ top m - B.pay m u₀ + t * e ∧
    ∀ P : Matrix k k ℝ, P.PosDef → ∑ o, B.p v o * sure g (P + B.told Y L v o) ≤ ∑ o, B.p u₀ o * sure g (P + B.told Y L u₀ o + open Classical in if o ∈ T then t • Z else 0)

/-- What is no more than a sum of parts that can be asked, each at its own cost: a telling `X` that has the price `e`. -/
inductive Worth (B : Body k U O L) (Y : ℝ) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (T : Finset O) (β : ℝ) : ℝ → Matrix k k ℝ → Prop
  | part {e Z} : Askable B Y top g T β e Z → Worth B Y top g T β e Z
  | nought : Worth B Y top g T β 0 0
  | add {e e' Z Z'} : Worth B Y top g T β e Z → Worth B Y top g T β e' Z' → Worth B Y top g T β (e + e') (Z + Z')
  | less {e e' X Z} : Worth B Y top g T β e Z → X.PosSemidef → Under X Z → e ≤ e' → Worth B Y top g T β e' X

/-- **Bodies in which more can always be asked, where moves go by chance.** In the courses `T` something is told, with a chance of `q` at least by any way; in the others nothing is. Two ways `u`, `u'` and a world `w`: when `u` has met the course `o`, let `u'` be thought to have met `o'` by the chance `j o o'`, so that it has its own chance over all. Then `u'` tells no more than four times `u`, and `D`, and `X o o'`. `D` is one for all courses. These have prices, that come to no more than `c` times what the two ways lose in `w`, four parts of the one and two of the other. -/
structure Asks (B : Body k U O L) (Y : ℝ) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (T : Finset O) (q c β : ℝ) : Prop where
  hc : 0 ≤ c
  hβ : 0 ≤ β
  hq : 0 < q
  tells : ∀ u, q ≤ ∑ o ∈ T, B.p u o
  silent : ∀ u, ∀ o ∉ T, B.told Y L u o = 0
  best : ∀ m, ∃ u, B.pay m u = top m
  drawn : ∀ w u u', ∃ (j : O → O → ℝ) (D : Matrix k k ℝ) (d : ℝ) (X : O → O → Matrix k k ℝ) (x : O → O → ℝ), (∀ o o', 0 ≤ j o o') ∧ (∀ o, ∑ o', j o o' = 1) ∧ (∀ o', ∑ o, B.p u o * j o o' = B.p u' o') ∧
    Worth B Y top g T β d D ∧ (∀ o o', Worth B Y top g T β (x o o') (X o o')) ∧
    (∀ o ∈ T, ∀ o', j o o' = 0 ∨ Under (B.told Y L u' o') ((4 : ℝ) • B.told Y L u o + (D + X o o'))) ∧ (∀ o ∉ T, ∀ o', j o o' = 0 ∨ B.told Y L u' o' = 0) ∧
    d + ∑ o ∈ T, ∑ o', j o o' * x o o' ≤ c * (4 * (top w - B.pay w u) + 2 * (top w - B.pay w u'))

/-- What is known after the way `u`, by the course `o`. -/
noncomputable def then_known (B : Body k U O L) (M : Mind k H Y) (h : H) (u : U) (o : O) : Matrix k k ℝ := (M.C h)⁻¹ + B.told Y L u o

/-- What isn't known after the way `u`, in the mean over its courses. -/
noncomputable def left_open (B : Body k U O L) (M : Mind k H Y) (g : ι → k → ℝ) (h : H) (u : U) : ℝ := ∑ o, B.p u o * sure g (then_known B M h u o)

/-- What a way gives away by the mean, and `m + 1` times what isn't known after it, in the mean over its courses: `m` the episodes DONE. -/
noncomputable def count_done (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (m : ℕ) (h : H) (u : U) : ℝ :=
  top (M.mean h) - B.pay (M.mean h) u + (m + 1) * left_open B M g h u

/-- **The agent**: `act m h`, the way at the record `h` after `m` episodes, is the best by `count_done` or within `η h` of it. It isn't told how long it will live. -/
def Nearly (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (η : H → ℝ) (act : ℕ → H → U) : Prop :=
  ∀ m h u, count_done B M top g m h (act m h) ≤ count_done B M top g m h u + η h

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {T : Finset O} {η : H → ℝ} {act : ℕ → H → U}

lemma known_pos (h u o) : (then_known B M h u o).PosDef := (M.pos h).inv.add_posSemidef (told_psd B L u o)

lemma known_more (h u o) : Under (M.C h)⁻¹ (then_known B M h u o) := fun y => by
  rw [then_known, add_mulVec, dotProduct_add]; linarith [psd_form (told_psd (Y := Y) B L u o) y]

lemma left_nn (h u) : 0 ≤ left_open B M g h u := sum_nonneg fun o _ => mul_nonneg (B.nn u o) (PricedEpisodes.doubt_nonneg (known_pos h u o))

lemma left_less (h u) : left_open B M g h u ≤ sure g (M.C h)⁻¹ := by
  refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (doubt_mono (M.pos h).inv (known_pos h u o) (known_more h u o)) (B.nn u o)).trans (le_of_eq ?_)
  rw [← sum_mul, B.one, one_mul]

lemma asks_nn {A Z : Matrix k k ℝ} (hZ : Z.PosSemidef) : 0 ≤ (fall g A * Z).trace := by
  rw [fall_asks]; exact mul_nonneg (by norm_num) (sum_nonneg fun l _ => psd_form hZ _)

lemma worth_psd {e : ℝ} {X : Matrix k k ℝ} (h : Worth B Y top g T β e X) : 0 ≤ e ∧ X.PosSemidef := by
  induction h with
  | part h => exact ⟨h.1, h.2.1⟩
  | nought => exact ⟨le_rfl, .zero⟩
  | add _ _ h h' => exact ⟨add_nonneg h.1 h'.1, h.2.add h'.2⟩
  | less _ hX _ he h => exact ⟨h.1.trans he, hX⟩

lemma worth_scale {e a : ℝ} {X : Matrix k k ℝ} (ha : 0 < a) (h : Worth B Y top g T β e X) : Worth B Y top g T β (a * e) (a • X) := by
  induction h with
  | part h =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    refine .part ⟨mul_nonneg ha.le h1, h2.smul ha.le, fun y => ?_, fun m u₀ t ht => ?_⟩
    · have := mul_le_mul_of_nonneg_left (h3 y) ha.le
      rw [one_form] at this ⊢
      rw [smul_mulVec, dotProduct_smul, smul_eq_mul]; exact this.trans (le_of_eq (by ring))
    · obtain ⟨v, v1, v2⟩ := h4 m u₀ (t * a) (by positivity)
      exact ⟨v, by rwa [← mul_assoc], by simpa only [mul_smul] using v2⟩
  | nought => rw [mul_zero, smul_zero]; exact .nought
  | add _ _ h h' => rw [mul_add, smul_add]; exact .add h h'
  | less _ hX hZ he h => exact .less h (hX.smul ha.le) (fun y => by simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]; exact mul_le_mul_of_nonneg_left (hZ y) ha.le) (mul_le_mul_of_nonneg_left he ha.le)

lemma worth_sum {J : Type*} (s : Finset J) {e : J → ℝ} {X : J → Matrix k k ℝ} (h : ∀ i ∈ s, Worth B Y top g T β (e i) (X i)) : Worth B Y top g T β (∑ i ∈ s, e i) (∑ i ∈ s, X i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using Worth.nought
  | insert a s ha ih => rw [sum_insert ha, sum_insert ha]; exact .add (h a (mem_insert_self _ _)) (ih fun i hi => h i (mem_insert_of_mem hi))

/-- **No telling is worth more than its cost, by the falls after the way lived, in the mean over the course.** The way is chosen before the course is known: so what is asked for doesn't hang on it. -/
lemma price_held (hη : Close M g β η) (hn : Nearly B M top g η act) (m h) {e : ℝ} {X : Matrix k k ℝ} (hX : Worth B Y top g T β e X) :
    (m + 1) * ∑ o ∈ T, B.p (act m h) o * (fall g (then_known B M h (act m h) o) * X).trace ≤ 4 * e := by
  classical
  set K := then_known B M h (act m h) with hK
  set r := B.p (act m h) with hr
  have K0 : ∀ o, (K o).PosDef := known_pos h _
  have m0 : (0 : ℝ) < m + 1 := by positivity
  have r0 : ∀ o, 0 ≤ r o := B.nn _
  induction hX with
  | nought => simp
  | add _ _ h h' =>
    simp only [mul_add, trace_add, sum_add_distrib]; linarith
  | less _ _ hZ he h =>
    refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (asks_under (fall_shape (g := g) (K o)) hZ) (r0 o)) m0.le) (h.trans (by linarith))
  | @part e Z hZ =>
    obtain ⟨e0, z0, zb, hv⟩ := hZ
    have E := hη.pos h
    rcases e0.eq_or_lt with e0 | e0
    · have h2 : ∀ o ∈ T, r o * (fall g (K o) * Z).trace ≤ 0 := fun o _ => by
        have := asks_under (fall_shape (g := g) (K o)) zb
        rw [← e0, mul_zero, zero_smul, mul_zero, trace_zero] at this
        exact mul_nonpos_of_nonneg_of_nonpos (r0 o) this
      rw [← e0, mul_zero]; exact mul_nonpos_of_nonneg_of_nonpos m0.le (sum_nonpos h2)
    obtain ⟨v, v1, v2⟩ := hv (M.mean h) (act m h) (η h / e) (by positivity)
    have h2 : ∀ o ∈ T, r o * (η h / e * (fall g (K o) * Z).trace) ≤ r o * (2 * (sure g (K o) - sure g (K o + (η h / e) • Z))) := fun o _ => by
      refine mul_le_mul_of_nonneg_left ?_ (r0 o)
      have := drop (g := g) (K0 o) z0 (b := e / η h) (t := η h / e) (by positivity) (by positivity) fun y => by
        refine (zb y).trans ?_
        have a1 := hη.known h y
        have a2 := known_more (B := B) (M := M) h (act m h) o y
        rw [one_form] at a1
        rw [one_form, smul_mulVec, dotProduct_smul, smul_eq_mul]
        have a3 := mul_le_mul_of_nonneg_left (a1.trans a2) (by positivity : 0 ≤ e / η h)
        refine le_trans (le_of_eq ?_) a3
        field_simp
      rw [show η h / e * (e / η h) = 1 by field_simp] at this
      linarith
    have h3 : left_open B M g h v ≤ left_open B M g h (act m h) - ∑ o ∈ T, r o * (sure g (K o) - sure g (K o + (η h / e) • Z)) := by
      refine (v2 _ (M.pos h).inv).trans (le_of_eq ?_)
      rw [left_open, ← hK, ← hr, ← sum_add_sum_compl T, ← sum_add_sum_compl T (fun o => r o * sure g (K o))]
      have a1 : ∑ o ∈ T, r o * sure g ((M.C h)⁻¹ + B.told Y L (act m h) o + if o ∈ T then (η h / e) • Z else 0) = ∑ o ∈ T, r o * sure g (K o + (η h / e) • Z) := Finset.sum_congr rfl fun o ho => by simp only [ho, ite_true]; rfl
      have a2 : ∑ o ∈ Tᶜ, r o * sure g ((M.C h)⁻¹ + B.told Y L (act m h) o + if o ∈ T then (η h / e) • Z else 0) = ∑ o ∈ Tᶜ, r o * sure g (K o) := Finset.sum_congr rfl fun o ho => by simp only [mem_compl.1 ho, ite_false, add_zero]; rfl
      rw [a1, a2]; simp only [mul_sub, sum_sub_distrib]; ring
    have h4 := hn m h v
    rw [count_done, count_done] at h4
    have h5 := mul_le_mul_of_nonneg_left h3 m0.le
    have h6 := mul_le_mul_of_nonneg_left (sum_le_sum h2) m0.le
    rw [div_mul_cancel₀ _ e0.ne'] at v1
    simp only [mul_left_comm (r _) (2 : ℝ), mul_left_comm (r _) (η h / e), ← Finset.mul_sum] at h6
    have h7 : η h / e * ((m + 1) * ∑ o ∈ T, r o * (fall g (K o) * Z).trace) ≤ 4 * η h := by linarith
    rw [div_mul_eq_mul_div, div_le_iff₀ e0] at h7
    exact le_of_mul_le_mul_left (by linarith : η h * _ ≤ η h * (4 * e)) E

/-- What a telling is worth over the rest of a life, by its falls. A course that tells nothing leaves the fall as it was, and one that tells comes with a chance of `q`: hence `1 / q`. -/
lemma met_life (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (hn : Nearly B M top g η act) {e : ℝ} {X : Matrix k k ℝ} (hX : Worth B Y top g T β e X) (v n) : n + 1 ≤ N → ∀ h : H,
    count B M (met M g X) (run act N) (n + 1) v h ≤ ENNReal.ofReal (((fall g (M.C h)⁻¹ * X).trace + 4 * e * ∑ m ∈ range n, ((N - 1 - m : ℕ) : ℝ)⁻¹) / q) := by
  classical
  obtain ⟨e0, X0⟩ := worth_psd hX
  have q0 := A.hq
  have x0 : ∀ A : Matrix k k ℝ, 0 ≤ (fall g A * X).trace := fun A' => asks_nn X0
  induction n with
  | zero =>
    intro _ h
    have q1 : q ≤ 1 := (A.tells (act 0 h)).trans ((sum_le_univ_sum_of_nonneg (B.nn _)).trans (B.one _).le)
    simp only [count, Finset.sum_range_zero, mul_zero, add_zero, tell_same B M hY, sum_const_zero, met]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [le_div_iff₀ q0]; exact mul_le_of_le_one_right (x0 _) q1
  | succ n ih =>
    intro hN h
    set a := run act N (n + 1) h with ha
    set b := 4 * e with hb
    have b0 : 0 ≤ b := by positivity
    set S := ∑ m ∈ range n, ((N - 1 - m : ℕ) : ℝ)⁻¹ with hS
    have S0 : 0 ≤ S := sum_nonneg fun _ _ => by positivity
    set r := B.p a with hr
    have r1 : ∑ o ∈ T, r o + ∑ o ∈ Tᶜ, r o = 1 := by rw [sum_add_sum_compl, B.one]
    have h1 : ∀ o, B.tell M (count B M (met M g X) (run act N) (n + 1)) a o L v h ≤ ENNReal.ofReal (((fall g (then_known B M h a o) * X).trace + b * S) / q) := fun o => by
      refine (tell_goes B M a o L (g := fun _ _ => ENNReal.ofReal (((fall g (then_known B M h a o) * X).trace + b * S) / q)) v h fun h' g' => ?_).trans (le_of_eq (tell_same B M hY _ _ _ _ _ _))
      have := ih (by omega) h'
      rwa [goes_told B M hY _ _ _ _ _ g'] at this
    rw [count]
    refine (add_le_add le_rfl (sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_right (h1 o) _)).trans ?_
    have nn : ∀ o, 0 ≤ ((fall g (then_known B M h a o) * X).trace + b * S) / q := fun o => by have := x0 (then_known B M h a o); positivity
    simp only [← ENNReal.ofReal_mul (B.nn _ _), met]
    rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn _ _) (nn o), ← ENNReal.ofReal_add (x0 _) (sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (nn o))]
    refine ENNReal.ofReal_le_ofReal ?_
    have h2 := price_held hη hn (N - 1 - (n + 1)) h hX
    have e : ((N - 1 - (n + 1) : ℕ) : ℝ) + 1 = (N - 1 - n : ℕ) := by exact_mod_cast (by omega : N - 1 - (n + 1) + 1 = N - 1 - n)
    have p : (0 : ℝ) < (N - 1 - n : ℕ) := by exact_mod_cast (by omega : 0 < N - 1 - n)
    rw [e, mul_comm, ← le_div_iff₀ p, div_eq_mul_inv] at h2
    rw [sum_range_succ, ← hS, ← sum_add_sum_compl T]
    have e1 : ∑ o ∈ T, r o * (((fall g (then_known B M h a o) * X).trace + b * S) / q) = (∑ o ∈ T, r o * (fall g (then_known B M h a o) * X).trace + (∑ o ∈ T, r o) * (b * S)) / q := by
      rw [sum_mul, ← sum_add_distrib, sum_div]; exact Finset.sum_congr rfl fun o _ => by ring
    have e2 : ∑ o ∈ Tᶜ, r o * (((fall g (then_known B M h a o) * X).trace + b * S) / q) = (∑ o ∈ Tᶜ, r o) * ((fall g (M.C h)⁻¹ * X).trace + b * S) / q := by
      rw [sum_mul, sum_div]; exact Finset.sum_congr rfl fun o ho => by rw [then_known, A.silent a o (mem_compl.1 ho), add_zero]; ring
    rw [e1, e2, ← add_div, le_div_iff₀ q0, add_mul, div_mul_cancel₀ _ q0.ne']
    have h3 := mul_le_mul_of_nonneg_left (A.tells a) (x0 (M.C h)⁻¹)
    have e3 : ∑ o ∈ Tᶜ, r o = 1 - ∑ o ∈ T, r o := by linarith
    rw [e3]
    have h4 : ∑ o ∈ T, r o * (fall g (then_known B M h a o) * X).trace ≤ b * ((N - 1 - n : ℕ) : ℝ)⁻¹ := h2
    linarith

/-- What a telling could have been worth in an episode, by the falls met after it, in the courses that tell. -/
lemma price_after (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (hn : Nearly B M top g η act) {e : ℝ} {X : Matrix k k ℝ} (hX : Worth B Y top g T β e X) (n) (hnN : n < N) (w h) :
    ∑ o ∈ T, ENNReal.ofReal (B.p (run act N n h) o) * B.tell M (count B M (met M g X) (run act N) n) (run act N n h) o L w h ≤ ENNReal.ofReal (4 * (1 + Real.log N) / q * e) := by
  classical
  obtain ⟨e0, X0⟩ := worth_psd hX
  have q0 := A.hq
  set a := run act N n h with ha
  set r := B.p a with hr
  have r0 : ∀ o, 0 ≤ r o := B.nn a
  have r1 : ∑ o ∈ T, r o ≤ 1 := (sum_le_univ_sum_of_nonneg r0).trans (B.one a).le
  have x0 : ∀ A : Matrix k k ℝ, 0 ≤ (fall g A * X).trace := fun A' => asks_nn X0
  rcases n with _ | n
  · simp only [count, tell_same B M hY, mul_zero, sum_const_zero, zero_le]
  set b := 4 * e with hb
  have b0 : 0 ≤ b := by positivity
  set S := ∑ m ∈ range n, ((N - 1 - m : ℕ) : ℝ)⁻¹ with hS
  have S0 : 0 ≤ S := sum_nonneg fun _ _ => by positivity
  have nn : ∀ o, 0 ≤ ((fall g (then_known B M h a o) * X).trace + b * S) / q := fun o => by have := x0 (then_known B M h a o); positivity
  have h1 : ∀ o, ENNReal.ofReal (r o) * B.tell M (count B M (met M g X) (run act N) (n + 1)) a o L w h ≤ ENNReal.ofReal (r o * (((fall g (then_known B M h a o) * X).trace + b * S) / q)) := fun o => by
    rw [ENNReal.ofReal_mul (r0 o)]
    refine mul_le_mul_right ?_ _
    refine (tell_goes B M a o L (g := fun _ _ => ENNReal.ofReal (((fall g (then_known B M h a o) * X).trace + b * S) / q)) w h fun h' g' => ?_).trans (le_of_eq (tell_same B M hY _ _ _ _ _ _))
    have := met_life A hY hη hn hX w n (by omega : n + 1 ≤ N) h'
    rwa [goes_told B M hY _ _ _ _ _ g'] at this
  refine (sum_le_sum fun o _ => h1 o).trans ?_
  rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (r0 o) (nn o)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h2 := price_held hη hn (N - 1 - (n + 1)) h hX
  have e : ((N - 1 - (n + 1) : ℕ) : ℝ) + 1 = (N - 1 - n : ℕ) := by exact_mod_cast (by omega : N - 1 - (n + 1) + 1 = N - 1 - n)
  have p : (0 : ℝ) < (N - 1 - n : ℕ) := by exact_mod_cast (by omega : 0 < N - 1 - n)
  rw [e, mul_comm, ← le_div_iff₀ p, div_eq_mul_inv] at h2
  have h4 : ∑ o ∈ T, r o * (fall g (then_known B M h a o) * X).trace ≤ b * ((N - 1 - n : ℕ) : ℝ)⁻¹ := h2
  have e1 : ∑ o ∈ T, r o * (((fall g (then_known B M h a o) * X).trace + b * S) / q) = (∑ o ∈ T, r o * (fall g (then_known B M h a o) * X).trace + (∑ o ∈ T, r o) * (b * S)) / q := by
    rw [sum_mul, ← sum_add_distrib, sum_div]; exact Finset.sum_congr rfl fun o _ => by ring
  have h5 := ones N (n + 1) hnN
  rw [sum_range_succ, ← hS] at h5
  have h6 := mul_le_mul_of_nonneg_left h5 b0
  have h7 := mul_le_mul_of_nonneg_right r1 (by positivity : 0 ≤ b * S)
  rw [e1, div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ q0.le
  rw [hb] at *; linarith
end General

section General
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c q β : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {T : Finset O} {η : H → ℝ} {act : ℕ → H → U}

/-- In every world: what is given away over the rest of a life, against what isn't known then. -/
lemma gives_life (R : Bends B top g κ) (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (w n) : n ≤ N → ∀ h : H,
    count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (run act N) n w h ≤ ENNReal.ofReal 2 * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) n w h + ENNReal.ofReal ((N - n : ℕ) * sure g (M.C h)⁻¹) := by
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  induction n with
  | zero => intro _ h; simp [count]
  | succ n ih =>
    intro hN h
    simp only [count]
    set a := run act N n h with ha'
    set cs := count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) n
    have h1 : ∀ o, B.tell M (count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (run act N) n) a o L w h ≤ ENNReal.ofReal 2 * B.tell M cs a o L w h + ENNReal.ofReal ((N - n : ℕ) * sure g (then_known B M h a o)) := fun o => by
      have := tell_goes B M a o L (f := count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (run act N) n) (g := fun w h' => ENNReal.ofReal 2 * cs w h' + ENNReal.ofReal ((N - n : ℕ) * sure g (then_known B M h a o))) w h fun h' g' => by
        have := ih (by omega) h'
        rwa [goes_told B M hY _ _ _ _ _ g'] at this
      rwa [B.tell_add M hY (fun _ => ENNReal.ofReal ((N - n : ℕ) * sure g (then_known B M h a o))), B.tell_mul M (f := cs) (count_meas B M mc (fun n => ha _) n)] at this
    have s0 := sure_nn (M := M) (g := g) h
    have nn : ∀ o, 0 ≤ ((N - n : ℕ) : ℝ) * sure g (then_known B M h a o) := fun o => mul_nonneg (Nat.cast_nonneg _) (PricedEpisodes.doubt_nonneg (known_pos h a o))
    have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_right (h1 o) (ENNReal.ofReal (B.p a o))
    simp only [mul_add, sum_add_distrib, mul_left_comm (ENNReal.ofReal (B.p a _)) (ENNReal.ofReal 2), ← Finset.mul_sum, ← ENNReal.ofReal_mul (B.nn a _)] at h2
    rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn a o) (nn o)] at h2
    have e1 : ∑ o, B.p a o * (((N - n : ℕ) : ℝ) * sure g (then_known B M h a o)) = (N - n : ℕ) * left_open B M g h a := by
      rw [left_open, mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring
    rw [e1] at h2
    have h3 : ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) a) + ENNReal.ofReal ((N - n : ℕ) * left_open B M g h a) ≤ ENNReal.ofReal 2 * ENNReal.ofReal (sure g (M.C h)⁻¹) + ENNReal.ofReal ((N - (n + 1) : ℕ) * sure g (M.C h)⁻¹) := by
      rw [← ENNReal.ofReal_add (sub_nonneg.2 (R.up _ _)) (mul_nonneg (Nat.cast_nonneg _) (left_nn h a)), ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      obtain ⟨u, hu⟩ := A.best (M.mean h)
      have h3 := hn (N - 1 - n) h u
      have h4 := left_less (B := B) (M := M) (g := g) h u
      have e : ((N - 1 - n : ℕ) : ℝ) + 1 = (N - n : ℕ) := by exact_mod_cast (by omega : N - 1 - n + 1 = N - n)
      have e' : ((N - n : ℕ) : ℝ) = (N - (n + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - n = N - (n + 1) + 1)
      rw [count_done, count_done, hu, sub_self, zero_add, e] at h3
      have h5 := mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg (α := ℝ) (N - n))
      have h6 := hη.doubt h
      have : act (N - 1 - n) h = a := rfl
      rw [this] at h3
      rw [e'] at h3 h5 ⊢; linarith
    calc _ ≤ _ := add_le_add le_rfl h2
      _ = (ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) a) + ENNReal.ofReal ((N - n : ℕ) * left_open B M g h a)) + ENNReal.ofReal 2 * ∑ o, ENNReal.ofReal (B.p a o) * B.tell M cs a o L w h := by ring
      _ ≤ _ := (add_le_add h3 le_rfl).trans (le_of_eq (by ring))

/-- **And its asking pays**: what it gives away by its mean is no more than twice what it doesn't know. -/
theorem done_gives (R : Bends B top g κ) (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (N : ℕ) (h : H) :
    given B M top (run act N) N h ≤ ENNReal.ofReal 2 * unknown B M g (run act N) N h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have m1 : Measurable fun w => M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) N w h := (M.bel_meas h).mul ((count_meas B M mc (fun n => ha _) N).comp mh)
  rw [given, unknown, ← lintegral_const_mul _ m1]
  refine lintegral_mono fun w => ?_
  rw [mul_left_comm]
  refine mul_le_mul_right ?_ _
  simpa using gives_life R A hY hη ha hn w N le_rfl h

/-- **Its price is paid in the mean**, with `λ = 4 c (1 + log N) / q`. -/
theorem done_paid (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) {N : ℕ} (hN : 0 < N) :
    PaidMean B M top g 4 (4 * c * (1 + Real.log N) / q) 0 (fun _ _ _ => 0) (run act N) N := fun n hnN w h u' => by
  classical
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  have c0 := A.hc
  have q0 := A.hq
  set u := run act N n h with hu
  obtain ⟨j, D, d, X, x, j0, j1, j2, hD, hX, near, dumb, cost⟩ := A.drawn w u u'
  set X' : O → O → Matrix k k ℝ := fun o o' => if o ∈ T ∧ j o o' ≠ 0 then D + X o o' else B.told Y L u' o' with hX'
  refine ⟨fun o o' => B.p u o * j o o', fun _ _ => 0, X', fun o o' => mul_nonneg (B.nn _ _) (j0 _ _), fun _ _ => le_rfl, fun o => by simp only [add_zero, ← Finset.mul_sum, j1, mul_one], fun o' => by simpa only [add_zero] using j2 o', fun o o' => ?_, ?_, by simp⟩
  · simp only [hX']
    split_ifs with e
    · exact (near o e.1 o').resolve_left e.2
    · intro y
      have := psd_form (told_psd (Y := Y) B L u o) y
      rw [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]; linarith
  set f : Matrix k k ℝ → O → ℝ≥0∞ := fun Z o => B.tell M (count B M (met M g Z) (run act N) n) u o L w h with hf
  have mX : ∀ X : Matrix k k ℝ, Measurable fun p : (k → ℝ) × H => count B M (met M g X) (run act N) n p.1 p.2 := fun X => count_meas B M (fun n => met_meas X n) (fun n => ha _) n
  have f0 : ∀ o, f 0 o = 0 := fun o => by
    have : count B M (met M g (0 : Matrix k k ℝ)) (run act N) n = fun _ _ => 0 := funext fun w => funext fun h => count_none B M hY n (fun m _ w h => by simp [met]) w h
    simp only [hf, this, tell_same B M hY]
  have fadd : ∀ Z Z' o, f (Z + Z') o ≤ f Z o + f Z' o := fun Z Z' o => by
    simp only [hf]; rw [← tell_both B M (mX Z)]
    exact tell_goes B M u o L w h fun h₁ _ => met_add (fun n => ha _) _ _ _ _ _
  set Λ := 4 * (1 + Real.log N) / q with hΛ
  have Λ0 : 0 ≤ Λ := by positivity
  have pay : ∀ {e : ℝ} {Z : Matrix k k ℝ}, Worth B Y top g T β e Z → ∑ o ∈ T, ENNReal.ofReal (B.p u o) * f Z o ≤ ENNReal.ofReal (Λ * e) := fun hZ => price_after A hY hη hn hZ n hnN w h
  have h1 : ∀ o ∉ T, ∑ o', ENNReal.ofReal (B.p u o * j o o') * f (X' o o') o = 0 := fun o ho => Finset.sum_eq_zero fun o' _ => by
    rcases dumb o ho o' with h | h
    · simp [h]
    · have : X' o o' = 0 := by simp only [hX', ho, false_and, ite_false, h]
      rw [this, f0, mul_zero]
  have h2 : ∀ o ∈ T, ∑ o', ENNReal.ofReal (B.p u o * j o o') * f (X' o o') o ≤ ENNReal.ofReal (B.p u o) * f D o + ∑ o', ENNReal.ofReal (j o o') * ENNReal.ofReal (Λ * x o o') := fun o ho => by
    have h3 : ∀ o', ENNReal.ofReal (B.p u o * j o o') * f (X' o o') o ≤ ENNReal.ofReal (j o o') * (ENNReal.ofReal (B.p u o) * f D o) + ENNReal.ofReal (j o o') * ENNReal.ofReal (Λ * x o o') := fun o' => by
      by_cases hj : j o o' = 0
      · simp [hj]
      · have : X' o o' = D + X o o' := by simp only [hX', ho, true_and]; exact ite_eq_left hj
        rw [this, mul_comm (B.p u o), ENNReal.ofReal_mul (j0 _ _), mul_assoc, ← mul_add]
        refine mul_le_mul_right ((mul_le_mul_right (fadd _ _ _) _).trans ?_) _
        rw [mul_add]
        exact add_le_add le_rfl ((single_le_sum (f := fun o => ENNReal.ofReal (B.p u o) * f (X _ o') o) (fun _ _ => zero_le) ho).trans (pay (hX _ o')))
    refine (sum_le_sum fun o' _ => h3 o').trans (le_of_eq ?_)
    rw [sum_add_distrib, ← sum_mul, ← ENNReal.ofReal_sum_of_nonneg fun o' _ => j0 _ _, j1, ENNReal.ofReal_one, one_mul]
  rw [← sum_add_sum_compl T, Finset.sum_eq_zero (s := Tᶜ) fun o ho => h1 o (mem_compl.1 ho), add_zero, add_zero]
  refine (sum_le_sum h2).trans ?_
  have x0 : ∀ o o', 0 ≤ x o o' := fun o o' => (worth_psd (hX o o')).1
  have e1 : ∑ o ∈ T, ∑ o', ENNReal.ofReal (j o o') * ENNReal.ofReal (Λ * x o o') = ENNReal.ofReal (Λ * ∑ o ∈ T, ∑ o', j o o' * x o o') := by
    rw [mul_sum, ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg Λ0 (sum_nonneg fun o' _ => mul_nonneg (j0 _ _) (x0 _ _))]
    refine Finset.sum_congr rfl fun o _ => ?_
    rw [mul_sum, ENNReal.ofReal_sum_of_nonneg fun o' _ => mul_nonneg Λ0 (mul_nonneg (j0 _ _) (x0 _ _))]
    exact Finset.sum_congr rfl fun o' _ => by rw [← ENNReal.ofReal_mul (j0 _ _)]; congr 1; ring
  rw [sum_add_distrib, e1]
  refine (add_le_add (pay hD) le_rfl).trans ?_
  rw [← ENNReal.ofReal_add (mul_nonneg Λ0 (worth_psd hD).1) (mul_nonneg Λ0 (sum_nonneg fun o _ => sum_nonneg fun o' _ => mul_nonneg (j0 _ _) (x0 _ _)))]
  refine ENNReal.ofReal_le_ofReal ?_
  have := mul_le_mul_of_nonneg_left cost Λ0
  rw [← mul_add]; exact this.trans (le_of_eq (by rw [hΛ]; ring))

/-- **The agent by the episodes done is near any agent, where moves go by chance too**: in every body of the class, from any belief and mean, for any number of episodes, nothing beside, and the agent isn't told the number. What the chance costs is `1 / q`. -/
theorem by_done (R : Bends B top g κ) (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act)
    {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal (5 * (κ + 2) * (1 + 4 * c * (1 + Real.log N) / q * (κ + 2))) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  have c0 := A.hc
  have q0 := A.hq
  have := near_bayes_mean (σ := run act N) (θ := 0) R hY (by positivity) le_rfl le_rfl le_rfl (by norm_num) (fun n => ha _) hσ' (fun _ => measurable_const) (done_paid A hY hη ha hn hN) (h := h) (by
    simp [count_none B M hY (f := fun _ _ _ => 0) N fun _ _ _ _ => rfl]) (done_gives R A hY hη ha hn N h)
  simpa using this

/-- **There is such an agent**, a function of its record that can be measured, wherever a list of ways comes as near as one likes to any. -/
theorem there_is (M : Mind k H Y) (R : Bends B top g κ) (hβ : 0 ≤ β) {l : ι} (hg : g l ≠ 0) (a : ℕ → U) (dense : ∀ m h u, ∀ ε > 0, ∃ i, count_done B M top g m h (a i) ≤ count_done B M top g m h u + ε) :
    ∃ η act, Close M g β η ∧ (∀ m, Measurable (act m)) ∧ Nearly B M top g η act := by
  have : Nonempty k := by
    by_contra hk; exact hg (funext fun i => (hk ⟨i⟩).elim)
  have t0 : ∀ h, 0 < (M.C h).trace := fun h => (M.pos h).trace_pos
  have s0 : ∀ h, 0 < sure g (M.C h)⁻¹ := fun h => by
    refine mul_pos (by norm_num) (sum_pos' (fun i _ => form_nonneg (M.pos h).inv.inv _) ⟨l, mem_univ _, ?_⟩)
    have := (M.pos h).inv.inv.dotProduct_mulVec_pos hg; rwa [star_trivial] at this
  set η : H → ℝ := fun h => min (sure g (M.C h)⁻¹) (1 / ((β + 1) * (M.C h).trace)) with hη
  have p0 : ∀ h, 0 < η h := fun h => lt_min (s0 h) (by have := t0 h; positivity)
  have mt : Measurable fun h => (M.C h).trace := Finset.measurable_sum _ fun i _ => meas_entry M.mC i i
  have mη : Measurable η := doubt_meas.min ((mt.const_mul _).const_div _)
  have mf : ∀ m u, Measurable fun h => ENNReal.ofReal (count_done B M top g m h u) := fun m u => by
    have m1 : ∀ o, Measurable fun h => (then_known B M h u o)⁻¹ := fun o => meas_inv (meas_matrix fun i j => (meas_entry (meas_inv M.mC) i j).add_const _)
    have m2 : ∀ o, Measurable fun h => sure g (then_known B M h u o) := fun o => (Finset.measurable_sum _ fun l _ => meas_dot measurable_const (meas_mulVec (m1 o) measurable_const)).const_mul _
    have m3 : Measurable fun h => left_open B M g h u := Finset.measurable_sum _ fun o _ => (m2 o).const_mul _
    exact (((R.mtop.comp M.mmean).sub ((meas_dot measurable_const M.mmean).sub measurable_const)).add (m3.const_mul _)).ennreal_ofReal
  have nn : ∀ m h u, 0 ≤ count_done B M top g m h u := fun m h u => add_nonneg (sub_nonneg.2 (R.up _ _)) (mul_nonneg (by positivity) (left_nn h u))
  have ex : ∀ m h, ∃ i, ENNReal.ofReal (count_done B M top g m h (a i)) ≤ (⨅ i, ENNReal.ofReal (count_done B M top g m h (a i))) + ENNReal.ofReal (η h) := fun m h => by
    have ht : (⨅ i, ENNReal.ofReal (count_done B M top g m h (a i))) ≠ ⊤ := ((iInf_le (fun i => ENNReal.ofReal (count_done B M top g m h (a i))) 0).trans_lt ENNReal.ofReal_lt_top).ne
    obtain ⟨i, hi⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right ht (ENNReal.ofReal_pos.2 (p0 h)).ne'); exact ⟨i, hi.le⟩
  classical
  refine ⟨η, fun m h => a (Nat.find (ex m h)), ⟨p0, fun h => min_le_left _ _, fun h y => ?_⟩, fun m => ?_, fun m h u => ?_⟩
  · rw [one_form]
    refine le_trans (mul_le_mul_of_nonneg_right ?_ (self_nonneg' y)) (least_known (M.pos h) (t0 h) y)
    have h1 := mul_le_mul_of_nonneg_right (min_le_right (sure g (M.C h)⁻¹) (1 / ((β + 1) * (M.C h).trace))) hβ
    refine h1.trans ?_
    have := t0 h
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) this]; nlinarith
  · exact measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (mf m _) ((Measurable.iInf fun i' => mf m _).add mη.ennreal_ofReal))
  · refine le_of_forall_pos_le_add fun ε hε => ?_
    obtain ⟨i, hi⟩ := dense m h u ε hε
    have h1 := (Nat.find_spec (ex m h)).trans (add_le_add (iInf_le _ i) le_rfl)
    rw [← ENNReal.ofReal_add (nn _ _ _) (p0 h).le, ENNReal.ofReal_le_ofReal_iff (add_nonneg (nn _ _ _) (p0 h).le)] at h1
    linarith

/-- So wherever the keys and the known pay go smoothly with the way. -/
theorem there_is_smooth [TopologicalSpace U] [TopologicalSpace.SeparableSpace U] [Nonempty U] (M : Mind k H Y) (R : Bends B top g κ) (A : Asks B Y top g T q c β) {l : ι} (hg : g l ≠ 0)
    (cp : ∀ o, Continuous fun u => B.p u o) (ck : ∀ l o, Continuous fun u => B.key l u o) (cf : Continuous B.fare) : ∃ η act, Close M g β η ∧ (∀ m, Measurable (act m)) ∧ Nearly B M top g η act := by
  have cd : ∀ {f f' : U → k → ℝ}, Continuous f → Continuous f' → Continuous fun u => f u ⬝ᵥ f' u := fun h h' => continuous_finsetSum _ fun i _ => ((continuous_apply i).comp h).mul ((continuous_apply i).comp h')
  have c1 : Continuous B.keys := continuous_finsetSum _ fun o _ => by
    exact (cp o).smul (continuous_finsetSum (range L) fun l _ => ck l o : Continuous fun u => ∑ l ∈ range L, B.key l u o)
  have c2 : ∀ h o, Continuous fun u => then_known B M h u o := fun h o => by
    refine continuous_matrix fun i j => ?_
    simp only [then_known, Body.told, Matrix.add_apply, Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply]
    have hh : ∀ l, Continuous fun u => (Y ^ 2)⁻¹ • (B.key l u o i * B.key l u o j) := fun l => continuous_const.mul (((continuous_apply i).comp (ck l o)).mul ((continuous_apply j).comp (ck l o)))
    have hs : Continuous fun u => ∑ l ∈ range L, (Y ^ 2)⁻¹ • (B.key l u o i * B.key l u o j) := continuous_finsetSum _ fun l _ => hh l
    exact continuous_const.add hs
  have c3 : ∀ h o, Continuous fun u => (then_known B M h u o)⁻¹ := fun h o => by
    have e : ∀ u, (then_known B M h u o)⁻¹ = (then_known B M h u o).det⁻¹ • (then_known B M h u o).adjugate := fun u => by rw [Matrix.inv_def, Ring.inverse_eq_inv']
    simp only [e]
    exact ((c2 h o).matrix_det.inv₀ fun u => (known_pos h u o).det_pos.ne').smul (c2 h o).matrix_adjugate
  have c4 : ∀ m h, Continuous fun u => count_done B M top g m h u := fun m h => by
    simp only [count_done, left_open, Body.pay]
    have h1 : ∀ o, Continuous fun u => B.p u o * sure g (then_known B M h u o) := fun o => (cp o).mul (Continuous.const_mul (continuous_finsetSum _ fun l _ => cd continuous_const (Continuous.matrix_mulVec (c3 h o) continuous_const)) _)
    exact (continuous_const.sub ((cd c1 continuous_const).sub cf)).add ((continuous_finsetSum _ fun o _ => h1 o).const_mul _)
  refine there_is M R A.hβ hg (TopologicalSpace.denseSeq U) fun m h u ε hε => ?_
  obtain ⟨i, hi⟩ := (TopologicalSpace.denseRange_denseSeq U).exists_mem_open ((isOpen_Iio (a := count_done B M top g m h u + ε)).preimage (c4 m h)) ⟨u, by simpa using hε⟩
  exact ⟨i, le_of_lt hi⟩
end General

/-! ### Bodies by chance: an episode that comes to nothing -/

section Lost
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c q β a : ℝ}
variable {B : Body k U O L} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {T : Finset O}

/-- The body `B`, but an episode comes to nothing by a chance of `1 - a`: then no act is paid for but its cost, nor tells anything. Else each counts `1 / a` times: the mean pay is that of `B`. -/
noncomputable def lost (B : Body k U O L) (a : ℝ) (a0 : 0 < a) (a1 : a ≤ 1) : Body k U (O × Bool) L where
  p u o := B.p u o.1 * if o.2 then a else 1 - a
  key l u o := if o.2 then a⁻¹ • B.key l u o.1 else 0
  fare := B.fare
  nn u o := mul_nonneg (B.nn u _) (by split_ifs <;> linarith)
  one u := by simp [Fintype.sum_prod_type, ← mul_add, B.one]
  mp o := (B.mp o.1).mul_const _
  mkey l o := by split_ifs; exacts [(B.mkey l o.1).const_smul a⁻¹, measurable_const]
  mfare := B.mfare

lemma lost_pay (a0 : 0 < a) (a1 : a ≤ 1) (v u) : (lost B a a0 a1).pay v u = B.pay v u := by
  have : (lost B a a0 a1).keys u = B.keys u := by
    simp only [Body.keys, lost, Fintype.sum_prod_type, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false, sum_const_zero, smul_zero, add_zero]
    refine Finset.sum_congr rfl fun o _ => ?_
    rw [← Finset.smul_sum, smul_smul, mul_assoc, mul_inv_cancel₀ a0.ne', mul_one]
  rw [Body.pay, Body.pay, this]; rfl

lemma lost_bends (R : Bends B top g κ) (a0 : 0 < a) (a1 : a ≤ 1) : Bends (lost B a a0 a1) top g κ :=
  ⟨R.hκ, R.mtop, fun v u => by rw [lost_pay]; exact R.up v u, R.low, R.high⟩

lemma lost_told (a0 : 0 < a) (a1 : a ≤ 1) (u o) : (lost B a a0 a1).told Y L u (o, true) = (a ^ 2)⁻¹ • B.told Y L u o := by
  simp only [Body.told, lost, ite_true, Finset.smul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [smul_vecMulVec, vecMulVec_smul, smul_smul, smul_smul, smul_smul]; congr 1; field_simp

lemma sure_scale {A : Matrix k k ℝ} (hA : A.PosDef) (ha : 0 < a) : sure g (a • A) = a⁻¹ * sure g A := by
  have h : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det _).1 hA.isUnit
  have : (a • A)⁻¹ = a⁻¹ • A⁻¹ := Matrix.inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ ha.ne', one_smul, mul_nonsing_inv _ h])
  simp only [PricedEpisodes.doubt, this, smul_mulVec, dotProduct_smul, smul_eq_mul, ← mul_sum]; ring

lemma lost_none (a0 : 0 < a) (a1 : a ≤ 1) (u o) : (lost B a a0 a1).told Y L u (o, false) = 0 := by simp [Body.told, lost]

lemma lost_worth (a0 : 0 < a) (a1 : a ≤ 1) {e : ℝ} {X : Matrix k k ℝ} (h : Worth B Y top g T β e X) : Worth (lost B a a0 a1) Y top g (T ×ˢ {true}) (β / a ^ 2) e ((a ^ 2)⁻¹ • X) := by
  classical
  have a2 : 0 < a ^ 2 := by positivity
  induction h with
  | nought => rw [smul_zero]; exact .nought
  | add _ _ h h' => rw [smul_add]; exact .add h h'
  | less _ hX hZ he h => exact .less h (hX.smul (by positivity)) (fun y => by simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]; exact mul_le_mul_of_nonneg_left (hZ y) (by positivity)) he
  | @part e Z hZ =>
    obtain ⟨e0, z0, zb, hv⟩ := hZ
    refine .part ⟨e0, z0.smul (by positivity), fun y => ?_, fun m u₀ t ht => ?_⟩
    · have := mul_le_mul_of_nonneg_left (zb y) (by positivity : 0 ≤ (a ^ 2)⁻¹)
      rw [one_form] at this ⊢
      rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
      exact this.trans (le_of_eq (by ring))
    · obtain ⟨v, v1, v2⟩ := hv m u₀ t ht
      refine ⟨v, by simpa only [lost_pay] using v1, fun P hP => ?_⟩
      have h4 := v2 (a ^ 2 • P) (hP.smul a2)
      have e1 : ∀ X : Matrix k k ℝ, X.PosSemidef → sure g (P + (a ^ 2)⁻¹ • X) = a ^ 2 * sure g (a ^ 2 • P + X) := fun X hX => by
        rw [show P + (a ^ 2)⁻¹ • X = (a ^ 2)⁻¹ • (a ^ 2 • P + X) by rw [smul_add, smul_smul, inv_mul_cancel₀ a2.ne', one_smul], sure_scale ((hP.smul a2).add_posSemidef hX) (by positivity), inv_inv]
      have e2 : ∀ o, sure g (P + (a ^ 2)⁻¹ • B.told Y L u₀ o + if o ∈ T then t • (a ^ 2)⁻¹ • Z else 0) = a ^ 2 * sure g (a ^ 2 • P + B.told Y L u₀ o + if o ∈ T then t • Z else 0) := fun o => by
        rw [add_assoc, show ((a ^ 2)⁻¹ • B.told Y L u₀ o + if o ∈ T then t • (a ^ 2)⁻¹ • Z else 0) = (a ^ 2)⁻¹ • (B.told Y L u₀ o + if o ∈ T then t • Z else 0) by rw [smul_add]; split_ifs; exacts [by rw [smul_comm t], by rw [smul_zero]], e1 _ ((told_psd B L u₀ _).add (by split_ifs; exacts [z0.smul ht.le, .zero])), add_assoc]
      have p1 : ∀ u o b, (lost B a a0 a1).p u (o, b) = B.p u o * if b then a else 1 - a := fun _ _ _ => rfl
      rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
      simp only [Fintype.sum_bool, lost_told, lost_none, p1, mem_product, mem_singleton, and_true, ite_true, Bool.false_eq_true, and_false, ite_false, add_zero, sum_add_distrib, e1 _ (told_psd B L v _), e2]
      have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ a * a ^ 2)
      rw [mul_sum, mul_sum] at h5
      have e3 : ∀ u, ∑ o, B.p u o * (1 - a) * sure g P = (1 - a) * sure g P := fun u => by rw [← sum_mul, ← sum_mul, B.one, one_mul]
      rw [e3, e3]
      refine add_le_add (le_trans (le_of_eq ?_) (h5.trans (le_of_eq ?_))) le_rfl <;> exact Finset.sum_congr rfl fun o _ => by ring

/-- **The class keeps such bodies**: `c` stays, and the chance to be told is `a` times what it was. -/
theorem lost_asks (A : Asks B Y top g T q c β) (a0 : 0 < a) (a1 : a ≤ 1) : Asks (lost B a a0 a1) Y top g (T ×ˢ {true}) (q * a) c (β / a ^ 2) where
  hc := A.hc
  hβ := div_nonneg A.hβ (sq_nonneg a)
  hq := mul_pos A.hq a0
  tells u := by
    rw [sum_product]; simp only [sum_singleton, lost, ite_true, ← sum_mul]
    exact mul_le_mul_of_nonneg_right (A.tells u) a0.le
  silent u o ho := by
    obtain ⟨o, b⟩ := o
    cases b
    · exact lost_none a0 a1 u o
    · rw [lost_told, A.silent u o fun h => ho (by simp [h]), smul_zero]
  best m := by simp only [lost_pay]; exact A.best m
  drawn w u u' := by
    obtain ⟨j, D, d, X, x, j0, j1, j2, hD, hX, near, dumb, cost⟩ := A.drawn w u u'
    refine ⟨fun o o' => if o.2 = o'.2 then j o.1 o'.1 else 0, (a ^ 2)⁻¹ • D, d, fun o o' => (a ^ 2)⁻¹ • X o.1 o'.1, fun o o' => x o.1 o'.1, fun o o' => ?_, fun o => ?_, fun o' => ?_, lost_worth a0 a1 hD, fun o o' => lost_worth a0 a1 (hX _ _), fun o ho o' => ?_, fun o ho o' => ?_, ?_⟩
    · dsimp only; split_ifs; exacts [j0 _ _, le_rfl]
    · obtain ⟨o, b⟩ := o
      rw [Fintype.sum_prod_type]; cases b <;> simp [j1]
    · obtain ⟨o', b⟩ := o'
      rw [Fintype.sum_prod_type]
      cases b <;> simp only [lost, Fintype.sum_bool, ite_true, Bool.false_eq_true, Bool.true_eq_false, ite_false, mul_zero, add_zero, zero_add, mul_right_comm _ _ (j _ _), ← sum_mul, j2]
    · obtain ⟨o, b⟩ := o
      obtain ⟨o', b'⟩ := o'
      obtain ⟨h1, h2⟩ := mem_product.1 ho
      obtain rfl : b = true := mem_singleton.1 h2
      cases b'
      · exact .inl (by simp)
      · refine (near o h1 o').imp (fun h => by simpa using h) fun h y => ?_
        have := mul_le_mul_of_nonneg_left (h y) (by positivity : 0 ≤ (a ^ 2)⁻¹)
        rw [lost_told, lost_told]
        simp only [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul] at this ⊢; linarith
    · obtain ⟨o, b⟩ := o
      obtain ⟨o', b'⟩ := o'
      cases b'
      · exact .inr (lost_none a0 a1 _ _)
      · cases b
        · exact .inl (by simp)
        · refine (dumb o (fun h => ho (by simp [h])) o').imp (fun h => by simpa using h) fun h => ?_
          rw [lost_told, h, smul_zero]
    · simp only [lost_pay]
      refine le_trans (le_of_eq ?_) cost
      rw [sum_product]; simp [Fintype.sum_prod_type]
end Lost

/-! ### One push, and the coin -/

section Push
variable {H : Type*} [MeasurableSpace H] {Y : ℝ}

/-- One act, a push `u` at the cost `u² / 2`, paid `u` times the hidden `v`. -/
noncomputable def push : Body Unit ℝ Unit 1 where
  p _ _ := 1
  key _ u _ _ := u
  fare u := u ^ 2 / 2
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := by fun_prop
  mfare := by fun_prop

/-- What the best push is paid. -/
noncomputable def height (v : Unit → ℝ) : ℝ := v () ^ 2 / 2

lemma push_loss (v u) : height v - push.pay v u = (u - v ()) ^ 2 / 2 := by
  have : push.keys u () = u := by simp [Body.keys, push]
  simp only [Body.pay, dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit, this, height]; simp only [push]; ring

lemma push_bends : Bends push height (fun _ _ => 1 : Unit → Unit → ℝ) 1 where
  hκ := le_rfl
  mtop := by unfold height; fun_prop
  up v u := by have := push_loss v u; nlinarith [sq_nonneg (u - v ())]
  low m := ⟨m, fun v => le_of_eq (by simp [height, dotProduct]; ring)⟩
  high m := ⟨m, fun v => le_of_eq (by simp [height, dotProduct]; ring)⟩

lemma push_told (u o) (y : Unit → ℝ) : y ⬝ᵥ push.told Y 1 u o *ᵥ y = (Y ^ 2)⁻¹ * (u * y ()) ^ 2 := by
  rw [Body.told, sum_range_one, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]; simp [push, dotProduct]

/-- One direction needs no more than one act: the push to the side where it costs no more. -/
lemma push_worth (hY : 0 < Y) (g : Unit → Unit → ℝ) (z : ℝ) : Worth push Y height g univ (2 / Y ^ 2) (z ^ 2 / 2) ((Y ^ 2)⁻¹ • vecMulVec (fun _ => z) (fun _ => z)) := by
  have fz : ∀ (y : Unit → ℝ), y ⬝ᵥ ((Y ^ 2)⁻¹ • vecMulVec (fun _ => z) (fun _ => z)) *ᵥ y = (Y ^ 2)⁻¹ * (z * y ()) ^ 2 := fun y => by
    rw [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]; simp [dotProduct]
  have pz : ((Y ^ 2)⁻¹ • vecMulVec (fun _ : Unit => z) (fun _ => z)).PosSemidef := by
    have := sum_psd ({0} : Finset ℕ) (fun _ _ => z : ℕ → Unit → ℝ) (by positivity : 0 ≤ (Y ^ 2)⁻¹); simpa using this
  refine .part ⟨by positivity, pz, fun y => ?_, fun m u₀ t ht => ?_⟩
  · rw [fz, one_form]; simp only [dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit]
    exact le_of_eq (by field_simp)
  · obtain ⟨v, v1, v2⟩ : ∃ v : ℝ, v ^ 2 = u₀ ^ 2 + t * z ^ 2 ∧ u₀ * m () ≤ v * m () := by
      have n0 : 0 ≤ u₀ ^ 2 + t * z ^ 2 := by positivity
      have s1 := Real.sq_sqrt n0
      have s2 : |u₀| ≤ √(u₀ ^ 2 + t * z ^ 2) := Real.abs_le_sqrt (by nlinarith [mul_nonneg ht.le (sq_nonneg z)])
      rcases le_total 0 (m ()) with h | h
      · exact ⟨_, s1, mul_le_mul_of_nonneg_right ((le_abs_self _).trans s2) h⟩
      · exact ⟨-√(u₀ ^ 2 + t * z ^ 2), by rw [neg_sq, s1], mul_le_mul_of_nonpos_right (by linarith [neg_abs_le u₀]) h⟩
    refine ⟨v, by rw [push_loss, push_loss]; nlinarith, fun P hP => sum_le_sum fun o _ => ?_⟩
    simp only [mem_univ, ite_true]
    refine mul_le_mul_of_nonneg_left (doubt_mono ((hP.add_posSemidef (told_psd _ _ _ _)).add_posSemidef (pz.smul ht.le)) (hP.add_posSemidef (told_psd _ _ _ _)) fun y => ?_) zero_le_one
    simp only [add_mulVec, dotProduct_add, smul_mulVec t, dotProduct_smul t, push_told, fz, smul_eq_mul, mul_pow, v1]
    exact le_of_eq (by ring)

lemma push_asks (hY : 0 < Y) (g : Unit → Unit → ℝ) : Asks push Y height g univ 1 1 (2 / Y ^ 2) := by
  refine ⟨zero_le_one, by positivity, one_pos, fun _ => by simp [push], fun _ o h => (h (mem_univ o)).elim, fun m => ⟨m (), by have := push_loss m (m ()); simp at this; linarith⟩, fun w u u' => ?_⟩
  refine ⟨fun _ _ => 1, _, _, fun _ _ => 0, fun _ _ => 0, fun _ _ => zero_le_one, by simp, by simp [push], .add (worth_scale (a := 4) (by norm_num) (push_worth hY g (u - w ()))) (worth_scale (a := 2) (by norm_num) (push_worth hY g (u' - w ()))), fun _ _ => .nought, fun o _ _ => .inr fun y => ?_, fun o h => (h (mem_univ o)).elim, ?_⟩
  · have fz : ∀ (z : ℝ) (y : Unit → ℝ), y ⬝ᵥ ((Y ^ 2)⁻¹ • vecMulVec (fun _ => z) (fun _ => z)) *ᵥ y = (Y ^ 2)⁻¹ * (z * y ()) ^ 2 := fun z y => by
      rw [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]; simp [dotProduct]
    simp only [add_mulVec, dotProduct_add, smul_mulVec (4 : ℝ), smul_mulVec (2 : ℝ), dotProduct_smul (4 : ℝ), dotProduct_smul (2 : ℝ), push_told, fz, smul_eq_mul, add_zero]
    have : (u' * y ()) ^ 2 ≤ 4 * (u * y ()) ^ 2 + 4 * ((u - w ()) * y ()) ^ 2 + 2 * ((u' - w ()) * y ()) ^ 2 := by
      nlinarith [mul_nonneg (sq_nonneg (y ())) (sq_nonneg (u + (u - w ()))), mul_nonneg (sq_nonneg (y ())) (sq_nonneg (u - (u - w ()) - (u' - w ()))), mul_nonneg (sq_nonneg (y ())) (sq_nonneg (w ()))]
    have := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ (Y ^ 2)⁻¹)
    linarith
  · simp only [push_loss, mul_zero, sum_const_zero, add_zero, one_mul]; exact le_rfl

/-- **The push that doubles or comes to nothing by a coin.** With the test in each life no agent meets it (`coin_none` in `review/untilwrong/UntilWrongLeastPlan.lean`). In the mean over lives there is one agent, not told how long it lives, that from every belief and mean and for every `N` is within `15 (1 + 24 (1 + log N))` of any agent. -/
theorem coin_done (M : Mind Unit H Y) (hY : 0 < Y) : ∃ act : ℕ → H → ℝ, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ σ' : ℕ → H → ℝ, (∀ n, Measurable (σ' n)) → ∀ h,
    ∫⁻ w, M.bel h w * (lost push (1 / 2) (by norm_num) (by norm_num)).lose M height (run act N) N w h ≤ ENNReal.ofReal (15 * (1 + 24 * (1 + Real.log N))) * ∫⁻ w, M.bel h w * (lost push (1 / 2) (by norm_num) (by norm_num)).lose M height σ' N w h := by
  have A := lost_asks (push_asks hY fun _ _ => 1) (a := 1 / 2) (by norm_num) (by norm_num)
  have R := lost_bends push_bends (a := 1 / 2) (by norm_num) (by norm_num)
  obtain ⟨η, act, h1, h2, h3⟩ := there_is_smooth M R A (l := ()) (fun e => one_ne_zero (congrFun e ())) (fun o => by simp only [lost, push]; exact continuous_const) (fun l o => by
    simp only [lost]; split_ifs
    · exact (continuous_pi fun _ => continuous_id : Continuous fun (u : ℝ) (_ : Unit) => u).const_smul (1 / 2 : ℝ)⁻¹
    · exact continuous_const) (by simp only [lost, push]; fun_prop)
  refine ⟨act, h2, fun N hN σ' hσ' h => (by_done R A hY h1 h2 h3 hN hσ' h).trans (le_of_eq ?_)⟩
  congr 2; ring
end Push

/-! ### A slow pattern that the acts lived don't see -/

section Slow
variable {k : Type*} [Fintype k] [DecidableEq k] {S : ℕ}

/-- A hill over each stretch of `j` acts, the stretch `b` as high as `a b`. -/
noncomputable def hills (j : ℕ) (a : ℕ → ℝ) (s : ℕ) : ℝ := a (s / j) * ((s % j : ℕ) * (j - (s % j : ℕ)))

lemma hills_at {j : ℕ} (a : ℕ → ℝ) (b : ℕ) {i : ℕ} (hi : i ≤ j) (hj : 0 < j) : hills j a (j * b + i) = a b * (i * (j - i)) := by
  rcases hi.eq_or_lt with rfl | h
  · have e : (i * b + i) % i = 0 := by simp
    rw [hills, e]; simp
  · rw [hills, Nat.mul_add_div hj, Nat.div_eq_of_lt h, Nat.mul_add_mod, Nat.mod_eq_of_lt h, add_zero]

lemma by_stretch (j : ℕ) {E : Type*} [AddCommMonoid E] (f : ℕ → E) (m : ℕ) : ∑ s ∈ range (j * m), f s = ∑ b ∈ range m, ∑ i ∈ range j, f (j * b + i) := by
  induction m with
  | zero => simp
  | succ m ih => rw [Nat.mul_succ, sum_range_add, ih, sum_range_succ]

lemma cut {E : Type*} [AddCommMonoid E] {n : ℕ} (h : n ≤ S) (f : ℕ → E) (hf : ∀ s, n ≤ s → f s = 0) : ∑ s ∈ range S, f s = ∑ s ∈ range n, f s :=
  (sum_subset (range_subset_range.2 h) fun s _ hs => hf s (not_lt.1 fun h => hs (mem_range.2 h))).symm

lemma hill_sq (x : ℝ) (n : ℕ) : ∑ i ∈ range n, ((i : ℝ) * (x - i)) ^ 2 = x ^ 2 * (n * (n - 1) * (2 * n - 1) / 6) - 2 * x * (n * (n - 1) / 2) ^ 2 + n * (n - 1) * (2 * n - 1) * (3 * n ^ 2 - 3 * n - 1) / 30 := by
  induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

lemma hill_steps (x : ℝ) (n : ℕ) : ∑ i ∈ range n, (((i + 1 : ℕ) : ℝ) * (x - (i + 1 : ℕ)) - i * (x - i)) ^ 2 = n * (x - 1) ^ 2 - 2 * (x - 1) * (n * (n - 1)) + 4 * (n * (n - 1) * (2 * n - 1) / 6) := by
  induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

/-- With twice as many acts as there are directions, and two more, there is a pattern over the acts that the places lived don't see, and that costs few moves: the longer the episode the fewer. -/
lemma unseen_slow {m : ℕ} (hm : Fintype.card k < m) (hS : 2 * m ≤ S) (x : ℕ → k → ℝ) :
    ∃ c : ℕ → ℝ, c 0 = 0 ∧ ∑ s ∈ range S, c s ^ 2 = 1 ∧ ∑ s ∈ range S, (c (s + 1) - c s) ^ 2 ≤ 23 * m ^ 2 / S ^ 2 ∧ ∑ s ∈ range S, c s • x s = 0 := by
  set j := S / m with hj
  have m0 : 0 < m := by omega
  have j2 : 2 ≤ j := (Nat.le_div_iff_mul_le m0).2 hS
  have j0 : 0 < j := by omega
  have jS : j * m ≤ S := Nat.div_mul_le_self S m
  have Sj : S < (j + 1) * m := by have := Nat.lt_div_mul_add (a := S) m0; rw [add_mul, one_mul]; exact this
  obtain ⟨a, a1, a2⟩ := unseen hm fun b => ∑ i ∈ range j, ((i : ℝ) * (j - i)) • x (j * b + i)
  set a' : ℕ → ℝ := fun b => if h : b < m then a ⟨b, h⟩ else 0 with ha'
  have a3 : ∑ b ∈ range m, a' b ^ 2 = 1 := by rw [sum_range, ← a1]; exact Finset.sum_congr rfl fun b _ => by simp [ha']
  have a4 : ∑ b ∈ range m, a' b • ∑ i ∈ range j, ((i : ℝ) * (j - i)) • x (j * b + i) = 0 := by rw [sum_range, ← a2]; exact Finset.sum_congr rfl fun b _ => by simp [ha']
  have z0 : ∀ s, j * m ≤ s → hills j a' s = 0 := fun s hs => by
    have : ¬ s / j < m := by rw [not_lt, Nat.le_div_iff_mul_le j0, mul_comm]; exact hs
    simp [hills, ha', this]
  have J : (2 : ℝ) ≤ j := by exact_mod_cast j2
  set F : ℝ := ((j : ℝ) ^ 5 - j) / 30 with hF
  have F0 : 0 < F := by
    have : (j : ℝ) ^ 5 - j = j * (j ^ 2 - 1) * (j ^ 2 + 1) := by ring
    have h1 : 0 < (j : ℝ) ^ 2 - 1 := by nlinarith
    rw [hF, this]; positivity
  have h1 : ∑ s ∈ range S, hills j a' s ^ 2 = F := by
    rw [cut jS _ fun s hs => by rw [z0 s hs]; simp, by_stretch]
    calc _ = ∑ b ∈ range m, a' b ^ 2 * F := Finset.sum_congr rfl fun b _ => by
          rw [Finset.sum_congr rfl fun i hi => by rw [hills_at a' b (mem_range.1 hi).le j0, mul_pow], ← mul_sum, hill_sq, hF]; ring
      _ = F := by rw [← sum_mul, a3, one_mul]
  have h2 : ∑ s ∈ range S, (hills j a' (s + 1) - hills j a' s) ^ 2 = ((j : ℝ) ^ 3 - j) / 3 := by
    rw [cut jS _ fun s hs => by rw [z0 s hs, z0 (s + 1) (by omega)]; simp, by_stretch]
    calc _ = ∑ b ∈ range m, a' b ^ 2 * (((j : ℝ) ^ 3 - j) / 3) := Finset.sum_congr rfl fun b _ => by
          rw [Finset.sum_congr rfl fun i hi => by rw [add_assoc, hills_at a' b (mem_range.1 hi).le j0, hills_at a' b (Nat.succ_le_of_lt (mem_range.1 hi)) j0, ← mul_sub, mul_pow], ← mul_sum, hill_steps]; ring
      _ = _ := by rw [← sum_mul, a3, one_mul]
  have h3 : ∑ s ∈ range S, hills j a' s • x s = 0 := by
    rw [cut jS _ fun s hs => by rw [z0 s hs, zero_smul], by_stretch, ← a4]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Finset.smul_sum]
    exact Finset.sum_congr rfl fun i hi => by rw [hills_at a' b (mem_range.1 hi).le j0, mul_smul]
  have sF := Real.sq_sqrt F0.le
  refine ⟨fun s => (√F)⁻¹ * hills j a' s, by simp [hills], ?_, ?_, ?_⟩
  · simp only [mul_pow, ← mul_sum, h1, inv_pow, sF]; exact inv_mul_cancel₀ F0.ne'
  · simp only [← mul_sub, mul_pow, ← mul_sum, h2, inv_pow, sF]
    have S0 : (0 : ℝ) < S := by exact_mod_cast (by omega : 0 < S)
    have p1 : (S : ℝ) ≤ 3 / 2 * j * m := by
      have : (S : ℝ) ≤ (j + 1) * m := by exact_mod_cast Sj.le
      have mm : (0 : ℝ) < m := by exact_mod_cast m0
      nlinarith
    have p2 : (S : ℝ) ^ 2 ≤ (3 / 2 * j * m) ^ 2 := pow_le_pow_left₀ S0.le p1 2
    have h4 : 0 < (j : ℝ) ^ 2 - 1 := by nlinarith
    rw [inv_mul_eq_div, div_le_div_iff₀ F0 (by positivity)]
    have e1 : ((j : ℝ) ^ 3 - j) / 3 = j * (j ^ 2 - 1) / 3 := by ring
    have e2 : F = j * (j ^ 2 - 1) * (j ^ 2 + 1) / 30 := by rw [hF]; ring
    have p3 : 0 ≤ (j : ℝ) * (j ^ 2 - 1) / 3 := by positivity
    have p4 := mul_le_mul_of_nonneg_left p2 p3
    rw [e1, e2]
    have : 0 ≤ (j : ℝ) * (j ^ 2 - 1) * m ^ 2 := by positivity
    nlinarith
  · simp only [mul_smul, ← Finset.smul_sum, h3, smul_zero]

/-- What a sway costs, by the steps of its pattern. -/
lemma sway_steps {c : ℕ → ℝ} (c0 : c 0 = 0) (z : k → ℝ) : ∑ s : Fin S, sway (fun l : Fin S => c l) z s ⬝ᵥ sway (fun l : Fin S => c l) z s ≤ (∑ s ∈ range S, (c (s + 1) - c s) ^ 2) * (z ⬝ᵥ z) := by
  simp only [sway, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_assoc, ← sum_mul]
  refine mul_le_mul_of_nonneg_right ?_ (self_nonneg' z)
  rcases S with _ | S
  · simp
  rw [Fin.sum_univ_succ, sum_range_succ, sum_range]
  simp only [Fin.val_zero, lt_irrefl, dite_false, c0, sub_zero, mul_zero, zero_add, Fin.val_succ, Nat.succ_pos, dite_true, Nat.add_sub_cancel]
  refine le_add_of_le_of_nonneg (le_of_eq (Finset.sum_congr rfl fun s _ => ?_)) (sq_nonneg _)
  ring
end Slow

/-! ### Two courses drawn together -/

/-- Two chances over the same courses: when the one has met `o`, let the other meet the same as often as it can. What goes elsewhere is no more than the chances lie apart. -/
lemma couple {O : Type*} [Fintype O] [DecidableEq O] {a b : O → ℝ} {p : ℝ} (hp : 0 < p) (ha : ∀ o, p ≤ a o) (hb : ∀ o, 0 ≤ b o) (a1 : ∑ o, a o = 1) (b1 : ∑ o, b o = 1) :
    ∃ j : O → O → ℝ, (∀ o o', 0 ≤ j o o') ∧ (∀ o, ∑ o', j o o' = 1) ∧ (∀ o', ∑ o, a o * j o o' = b o') ∧ ∀ o, ∑ o', (if o = o' then 0 else j o o') ≤ |b o - a o| / p := by
  have a0 : ∀ o, 0 < a o := fun o => hp.trans_le (ha o)
  set τ := ∑ o, max (b o - a o) 0 with hτ
  have τ0 : 0 ≤ τ := sum_nonneg fun _ _ => le_max_right _ _
  have τ' : ∑ o, max (a o - b o) 0 = τ := by
    have : ∑ o, (max (b o - a o) 0 - max (a o - b o) 0) = 0 := by
      have e : ∑ o, (b o - a o) = 0 := by rw [sum_sub_distrib, a1, b1, sub_self]
      refine Eq.trans ?_ e
      exact Finset.sum_congr rfl fun o _ => by rcases le_total (a o) (b o) with h | h <;> simp [h]
    rw [sum_sub_distrib] at this; linarith
  have z1 : ∀ o, τ = 0 → max (b o - a o) 0 = 0 := fun o h => (sum_eq_zero_iff_of_nonneg fun _ _ => le_max_right _ _).1 (hτ.symm.trans h) o (mem_univ o)
  have z2 : ∀ o, τ = 0 → max (a o - b o) 0 = 0 := fun o h => (sum_eq_zero_iff_of_nonneg fun _ _ => le_max_right _ _).1 (τ'.trans h) o (mem_univ o)
  have on : ∀ {x : ℝ} (_ : τ = 0 → x = 0), x * (τ / τ) = x := fun {x} h => by
    rcases eq_or_ne τ 0 with e | e
    · rw [h e, zero_mul]
    · rw [div_self e, mul_one]
  have mm : ∀ o, a o - max (a o - b o) 0 = b o - max (b o - a o) 0 := fun o => by rcases le_total (a o) (b o) with h | h <;> simp [h]
  have nn : ∀ o, 0 ≤ a o - max (a o - b o) 0 := fun o => by rcases le_total (a o) (b o) with h | h <;> simp [h, hb o, (a0 o).le]
  refine ⟨fun o o' => (if o = o' then (a o - max (a o - b o) 0) / a o else 0) + max (a o - b o) 0 / a o * (max (b o' - a o') 0 / τ), fun o o' => ?_, fun o => ?_, fun o' => ?_, fun o => ?_⟩
  · exact add_nonneg (by split_ifs; exacts [div_nonneg (nn o) (a0 o).le, le_rfl]) (mul_nonneg (div_nonneg (le_max_right _ _) (a0 o).le) (div_nonneg (le_max_right _ _) τ0))
  · rw [sum_add_distrib, sum_ite_eq, ite_eq_left (mem_univ o), ← mul_sum, ← sum_div, ← hτ, on fun h => by rw [z2 o h, zero_div], ← add_div, sub_add_cancel, div_self (a0 o).ne']
  · have e : ∀ o, a o * ((if o = o' then (a o - max (a o - b o) 0) / a o else 0) + max (a o - b o) 0 / a o * (max (b o' - a o') 0 / τ)) = (if o = o' then a o - max (a o - b o) 0 else 0) + max (a o - b o) 0 * (max (b o' - a o') 0 / τ) := fun o => by
      have := (a0 o).ne'
      split_ifs <;> field_simp
      ring
    simp only [e]
    rw [sum_add_distrib, sum_ite_eq', ite_eq_left (mem_univ o'), ← sum_mul, τ', mul_div_assoc', mul_comm τ, ← mul_div_assoc', on (z1 o'), mm]; ring
  · have h1 : ∀ o', (if o = o' then 0 else (if o = o' then (a o - max (a o - b o) 0) / a o else 0) + max (a o - b o) 0 / a o * (max (b o' - a o') 0 / τ)) ≤ max (a o - b o) 0 / a o * (max (b o' - a o') 0 / τ) := fun o' => by
      split_ifs
      · exact mul_nonneg (div_nonneg (le_max_right _ _) (a0 o).le) (div_nonneg (le_max_right _ _) τ0)
      · rw [zero_add]
    refine (sum_le_sum fun o' _ => h1 o').trans ?_
    rw [← mul_sum, ← sum_div, ← hτ, on fun h => by rw [z2 o h, zero_div]]
    refine div_le_div₀ (abs_nonneg _) (max_le ?_ (abs_nonneg _)) hp (ha o)
    rw [abs_sub_comm]; exact le_abs_self _

/-! ### A chain that is kicked, by a chance that is partly in hand -/

section Kicked
variable {k H O A : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace A] [Fintype O] [DecidableEq O] {Y ρ p G χ : ℝ} {S : ℕ}

/-- Kicks by chance: in the course `o` the act `s` is kicked by `ξ o s`. How likely the courses are hangs on the stance `α` that is taken for the episode, `r α o`, and a stance has its toll. No course is rarer than `p`; one stance is free; in the mean the kicks lead the same way by any stance (`drift`); and a chance that is moved is paid for in proportion (`fair`). With one stance alone, `G = 0`. -/
structure Kicks (k O A : Type*) [Fintype k] [Fintype O] [MeasurableSpace A] (S : ℕ) (p G χ : ℝ) where
  r : A → O → ℝ
  ξ : O → Fin S → k → ℝ
  toll : A → ℝ
  free : A
  drift : k → ℝ
  p0 : 0 < p
  G0 : 0 ≤ G
  mr : ∀ o, Measurable fun α => r α o
  mtoll : Measurable toll
  rare : ∀ α o, p ≤ r α o
  one : ∀ α, ∑ o, r α o = 1
  toll_nn : ∀ α, 0 ≤ toll α
  toll_free : toll free = 0
  even : ∀ α, ∑ o, r α o • ∑ s, left s • ξ o s = drift
  fair : ∀ α α' o, |r α' o - r α o| ≤ G * (toll α + toll α')
  far : ∀ o o', ∑ s, (ξ o' s - ξ o s) ⬝ᵥ (ξ o' s - ξ o s) ≤ χ

/-- The ways that answer the kicks felt so far: where two courses kicked alike before the act `s`, its move is the same. -/
def felt (ξ : O → Fin S → k → ℝ) : Submodule ℝ (O → Fin S → k → ℝ) where
  carrier := {u | ∀ o o' s, (∀ s' < s, ξ o s' = ξ o' s') → u o s = u o' s}
  zero_mem' _ _ _ _ := rfl
  add_mem' h h' o o' s hs := by simp only [Pi.add_apply]; rw [h o o' s hs, h' o o' s hs]
  smul_mem' a _ h o o' s hs := by simp only [Pi.smul_apply]; rw [h o o' s hs]

lemma felt_blind (ξ : O → Fin S → k → ℝ) (a : Fin S → k → ℝ) : (fun _ => a) ∈ felt ξ := fun _ _ _ _ => rfl

variable (Q : Kicks k O A S p G χ) (W : Submodule ℝ (O → Fin S → k → ℝ))

/-- **The chain of `LeastPlan`, kicked.** A way is a move for each act in each course, `u o s`, and a stance; which moves there are is `W`. It moves, and is kicked; each place on the way is paid by where it is, and tells it. Moves cost as in the chain. -/
noncomputable def kicked (ρ : ℝ) : Body k (W × A) O S where
  p u o := Q.r u.2 o
  key l u o := place (u.1.1 o + Q.ξ o) l
  fare u := ∑ o, Q.r u.2 o * (ρ / 2 * ∑ s, u.1.1 o s ⬝ᵥ u.1.1 o s) + Q.toll u.2
  nn _ o := Q.p0.le.trans (Q.rare _ o)
  one _ := Q.one _
  mp o := (Q.mr o).comp measurable_snd
  mkey l o := (place_meas l).comp (((measurable_pi_apply o).comp (measurable_subtypeVal.comp measurable_fst)).add_const _)
  mfare := by
    have h : ∀ o s, Measurable fun u : W × A => u.1.1 o s := fun o s => (measurable_pi_apply s).comp ((measurable_pi_apply o).comp (measurable_subtypeVal.comp measurable_fst))
    exact (Finset.measurable_sum _ fun o _ => ((Q.mr o).comp measurable_snd).mul ((Finset.measurable_sum _ fun s _ => meas_dot (h o s) (h o s)).const_mul _)).add (Q.mtoll.comp measurable_snd)

/-- The best a kicked chain is paid. -/
noncomputable def crest (ρ : ℝ) (v : k → ℝ) : ℝ := crown S ρ v + Q.drift ⬝ᵥ v

lemma kicked_loss (hρ : 0 < ρ) (v : k → ℝ) (u : W × A) : crest Q ρ v - (kicked Q W ρ).pay v u = ∑ o, Q.r u.2 o * (ρ / 2 * ∑ s, (u.1.1 o s - go ρ v s) ⬝ᵥ (u.1.1 o s - go ρ v s)) + Q.toll u.2 := by
  obtain ⟨u, α⟩ := u
  have h1 : (kicked Q W ρ).keys (u, α) = ∑ o, Q.r α o • ((chain S ρ : Body k _ _ S).keys (u.1 o) + ∑ s, left s • Q.ξ o s) := by
    refine Finset.sum_congr rfl fun o _ => congrArg _ ?_
    rw [chain_keys, ← sum_add_distrib]
    have := chain_keys (ρ := ρ) (u.1 o + Q.ξ o)
    simp only [Body.keys, univ_unique, sum_singleton, chain, one_smul, Pi.add_apply, smul_add] at this
    exact this
  have h2 : ∑ o, Q.r α o * (crown S ρ v - (chain S ρ : Body k _ _ S).pay v (u.1 o)) = crown S ρ v - (∑ o, Q.r α o * ((chain S ρ : Body k _ _ S).keys (u.1 o) ⬝ᵥ v) - ((kicked Q W ρ).fare (u, α) - Q.toll α)) := by
    simp only [kicked, add_sub_cancel_right, mul_sub, sum_sub_distrib, ← sum_mul, Q.one, one_mul, Body.pay]; rfl
  have h3 : Q.drift ⬝ᵥ v = ∑ o, Q.r α o * ((∑ s, left s • Q.ξ o s) ⬝ᵥ v) := by simp only [← Q.even α, sum_dotProduct, smul_dotProduct, smul_eq_mul]
  simp only [← chain_loss hρ]
  rw [h2, Body.pay, h1, crest, h3]
  simp only [sum_dotProduct, smul_dotProduct, add_dotProduct, smul_eq_mul, mul_add, sum_add_distrib]; ring

lemma kicked_nn (hρ : 0 < ρ) (v : k → ℝ) (u : W × A) : 0 ≤ ∑ o, Q.r u.2 o * (ρ / 2 * ∑ s, (u.1.1 o s - go ρ v s) ⬝ᵥ (u.1.1 o s - go ρ v s)) :=
  sum_nonneg fun o _ => mul_nonneg (Q.p0.le.trans (Q.rare _ o)) (mul_nonneg (by positivity) (sum_nonneg fun _ _ => self_nonneg' _))

lemma kicked_bends (hρ : 0 < ρ) : Bends (kicked Q W ρ) (crest Q ρ) (rays S ρ) 1 := by
  have R := chain_bends (k := k) (S := S) hρ
  refine ⟨le_rfl, R.mtop.add (meas_dot measurable_const measurable_id), fun v u => ?_, fun m => ?_, fun m => ?_⟩
  · have := kicked_loss Q W hρ v u
    have := kicked_nn Q W hρ v u
    have := Q.toll_nn u.2
    linarith
  · obtain ⟨x, hx⟩ := R.low m
    exact ⟨x + Q.drift, fun v => by have := hx v; simp only [crest, add_dotProduct, dotProduct_sub] at *; linarith⟩
  · obtain ⟨x, hx⟩ := R.high m
    exact ⟨x + Q.drift, fun v => by have := hx v; simp only [crest, add_dotProduct, dotProduct_sub] at *; linarith⟩

/-- How much the best the agent finds may miss, in a kicked chain. -/
noncomputable def fine (S m : ℕ) (ρ Y : ℝ) : ℝ := 2 * S ^ 2 / (23 * m ^ 2 * ρ * Y ^ 2)

lemma kicked_told (u : W × A) (o) (y : k → ℝ) : y ⬝ᵥ (kicked Q W ρ).told Y S u o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l : Fin S, (place (u.1.1 o + Q.ξ o) l ⬝ᵥ y) ^ 2 := by
  rw [Body.told, form_sum, sum_range]; rfl

/-- **One place more, on top of any way.** The moves are swayed over the acts by a slow pattern, the same in every course, that in no course the places lived see; to the side where the moves cost no more. The stance stays. -/
lemma kicked_part {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) (hS : 2 * m ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (hY : 0 < Y) (hρ : 0 < ρ) (z : k → ℝ) :
    Worth (kicked Q W ρ) Y (crest Q ρ) (rays S ρ) univ (fine S m ρ Y) (ρ / 2 * (23 * m ^ 2 / S ^ 2) * (z ⬝ᵥ z)) ((Y ^ 2)⁻¹ • vecMulVec z z) := by
  have m0 : (0 : ℝ) < m := by exact_mod_cast (by omega : 0 < m)
  have S0 : (0 : ℝ) < S := by exact_mod_cast (by omega : 0 < S)
  have pz : ((Y ^ 2)⁻¹ • vecMulVec z z).PosSemidef := by
    have := sum_psd ({0} : Finset ℕ) (fun _ => z) (by positivity : 0 ≤ (Y ^ 2)⁻¹); simpa using this
  set a : ℝ := 23 * m ^ 2 / S ^ 2 with ha
  have a0 : 0 < a := by positivity
  refine .part ⟨mul_nonneg (by positivity) (self_nonneg' _), pz, fun y => ?_, fun v u₀ t ht => ?_⟩
  · rw [one_form, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]
    have h1 : (z ⬝ᵥ y) ^ 2 ≤ (z ⬝ᵥ z) * (y ⬝ᵥ y) := by simpa only [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ z y
    refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans (le_of_eq ?_)
    rw [ha, fine]; field_simp
  · obtain ⟨u₀, α⟩ := u₀
    have r0 : ∀ o, 0 ≤ Q.r α o := fun o => Q.p0.le.trans (Q.rare _ o)
    obtain ⟨c, c0, c1, c2, c3⟩ := unseen_slow (k := O × k) (by rwa [Fintype.card_prod]) hS fun l (i : O × k) => place (u₀.1 i.1 + Q.ξ i.1) l i.2
    set q := sway (fun l : Fin S => c l) z with hq
    -- to the side where the moves cost no more
    set A := ∑ o, Q.r α o * ∑ s, (u₀.1 o s - go ρ v s) ⬝ᵥ q s with hA
    obtain ⟨ε, e1, e2⟩ : ∃ ε : ℝ, ε ^ 2 = 1 ∧ ε * A ≤ 0 := by
      rcases le_total A 0 with h | h
      · exact ⟨1, by norm_num, by linarith⟩
      · exact ⟨-1, by norm_num, by linarith⟩
    have st := Real.sq_sqrt ht.le
    refine ⟨(u₀ + (ε * √t) • ⟨fun _ => q, blind q⟩, α), ?_, fun P hP => sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (r0 o)⟩
    · rw [kicked_loss Q W hρ, kicked_loss Q W hρ]
      dsimp only
      have e : ∀ o, ∑ s, ((u₀ + (ε * √t) • (⟨fun _ => q, blind q⟩ : W)).1 o s - go ρ v s) ⬝ᵥ ((u₀ + (ε * √t) • (⟨fun _ => q, blind q⟩ : W)).1 o s - go ρ v s) = ∑ s, (u₀.1 o s - go ρ v s) ⬝ᵥ (u₀.1 o s - go ρ v s) + 2 * (ε * √t) * ∑ s, (u₀.1 o s - go ρ v s) ⬝ᵥ q s + t * ∑ s, q s ⬝ᵥ q s := fun o => by
        rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
        refine Finset.sum_congr rfl fun s _ => ?_
        have : (u₀ + (ε * √t) • (⟨fun _ => q, blind q⟩ : W)).1 o s - go ρ v s = (u₀.1 o s - go ρ v s) + (ε * √t) • q s := by
          simp only [Submodule.coe_add, Submodule.coe_smul, Pi.add_apply, Pi.smul_apply]; abel
        rw [this]
        simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm (q s) (u₀.1 o s - go ρ v s)]
        linear_combination (q s ⬝ᵥ q s) * (√t ^ 2 * e1 + st)
      simp only [e]
      have gen : ∀ (x y : O → ℝ) (a b : ℝ), ∑ o, Q.r α o * (ρ / 2 * (x o + 2 * a * y o + b)) = ∑ o, Q.r α o * (ρ / 2 * x o) + ρ * a * ∑ o, Q.r α o * y o + (∑ o, Q.r α o) * (ρ / 2 * b) := fun x y a b => by
        rw [mul_sum, sum_mul, ← sum_add_distrib, ← sum_add_distrib]; exact Finset.sum_congr rfl fun o _ => by ring
      rw [gen, ← hA, Q.one, one_mul]
      have h1 := (sway_steps c0 z).trans (mul_le_mul_of_nonneg_right c2 (self_nonneg' z))
      have h2 : ρ * √t * (ε * A) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) e2
      have h3 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ ρ / 2 * t)
      rw [← hq, ← ha] at h3
      linarith
    · simp only [mem_univ, ite_true]
      refine doubt_mono ((hP.add_posSemidef (told_psd _ _ _ _)).add_posSemidef (pz.smul ht.le)) (hP.add_posSemidef (told_psd _ _ _ _)) fun y => ?_
      have e : ∀ l : Fin S, (place ((u₀ + (ε * √t) • (⟨fun _ => q, blind q⟩ : W)).1 o + Q.ξ o) l ⬝ᵥ y) ^ 2 = (place (u₀.1 o + Q.ξ o) l ⬝ᵥ y) ^ 2 + 2 * (ε * √t) * (z ⬝ᵥ y) * (c l * (place (u₀.1 o + Q.ξ o) l ⬝ᵥ y)) + t * (z ⬝ᵥ y) ^ 2 * c l ^ 2 := fun l => by
        have : (u₀ + (ε * √t) • (⟨fun _ => q, blind q⟩ : W)).1 o + Q.ξ o = (u₀.1 o + Q.ξ o) + (ε * √t) • q := by
          simp only [Submodule.coe_add, Submodule.coe_smul, Pi.add_apply, Pi.smul_apply]; abel
        rw [this, place_add, hq, sway_place _ z l l.2, add_dotProduct, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul]
        linear_combination (c l * (z ⬝ᵥ y)) ^ 2 * (√t ^ 2 * e1 + st)
      have c4 : ∑ l : Fin S, c l * (place (u₀.1 o + Q.ξ o) l ⬝ᵥ y) = 0 := by
        simp only [dotProduct, mul_sum]
        rw [sum_comm]
        refine Finset.sum_eq_zero fun j _ => ?_
        have := congrFun c3 (o, j)
        rw [sum_range] at this
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at this
        rw [← zero_mul (y j), ← this, sum_mul]
        exact Finset.sum_congr rfl fun l _ => by ring
      have c5 : ∑ l : Fin S, c l ^ 2 = 1 := by rw [← c1, sum_range]
      simp only [add_mulVec, dotProduct_add, smul_mulVec t, dotProduct_smul t, kicked_told, smul_eq_mul]
      rw [smul_mulVec, dotProduct_smul, form_vec]
      simp only [e, sum_add_distrib, ← mul_sum, c4, c5, smul_eq_mul]
      exact le_of_eq (by ring)

/-- What the places tell that the moves `x` lead to. -/
noncomputable def path (Y : ℝ) (x : Fin S → k → ℝ) : Matrix k k ℝ := ∑ l : Fin S, (Y ^ 2)⁻¹ • vecMulVec (place x l) (place x l)

/-- A whole path more, for `23 m²` times what its moves would cost, however long it is. -/
lemma path_worth {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) (hS : 2 * m ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (hY : 0 < Y) (hρ : 0 < ρ) (x : Fin S → k → ℝ) {e : ℝ} (he : 23 * m ^ 2 * (ρ / 2 * ∑ s, x s ⬝ᵥ x s) ≤ e) :
    Worth (kicked Q W ρ) Y (crest Q ρ) (rays S ρ) univ (fine S m ρ Y) e (path Y x) := by
  refine .less (worth_sum univ fun l _ => kicked_part Q W hm hS blind hY hρ (place x (l : Fin S))) (sum_psd _ _ (by positivity)) (fun y => le_rfl) (le_trans ?_ he)
  have S0 : (0 : ℝ) < S := by exact_mod_cast (by omega : 0 < S)
  have h := places_le x
  rw [sum_range] at h
  rw [← mul_sum]
  refine (mul_le_mul_of_nonneg_left h (by positivity)).trans (le_of_eq ?_)
  field_simp

lemma four (x a b c : ℝ) : (x - a + b + c) ^ 2 ≤ 4 * x ^ 2 + 4 * a ^ 2 + 4 * b ^ 2 + 4 * c ^ 2 := by
  nlinarith [sq_nonneg (x + a), sq_nonneg (x - b), sq_nonneg (x - c), sq_nonneg (a + b), sq_nonneg (a + c), sq_nonneg (b - c)]

/-- **A kicked chain is in the class**, whatever the kicks, if it has twice as many acts as there are directions times courses, and two more. `c` doesn't hang on how long it is. -/
theorem kicked_asks {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) (hS : 2 * m ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (hY : 0 < Y) (hρ : 0 < ρ) (hχ : 0 ≤ χ) :
    Asks (kicked Q W ρ) Y (crest Q ρ) (rays S ρ) univ 1 ((46 + 23 * (Fintype.card O * G * ρ * χ)) * m ^ 2 / p) (fine S m ρ Y) := by
  have p0 := Q.p0
  have G0 := Q.G0
  have r0 : ∀ α o, 0 ≤ Q.r α o := fun α o => p0.le.trans (Q.rare α o)
  refine ⟨by positivity, by unfold fine; positivity, one_pos, fun u => (Q.one u.2).ge, fun _ o h => (h (mem_univ o)).elim, fun v => ⟨(⟨_, blind (go ρ v)⟩, Q.free), ?_⟩, fun w u u' => ?_⟩
  · have := kicked_loss Q W hρ v (⟨_, blind (go ρ v)⟩, Q.free); simp [Q.toll_free] at this; linarith
  obtain ⟨j, j0, j1, j2, j3⟩ := couple p0 (Q.rare u.2) (r0 u'.2) (Q.one u.2) (Q.one u'.2)
  have loss : ∀ u : W × A, ∑ o, ρ / 2 * ∑ s, (u.1.1 o s - go ρ w s) ⬝ᵥ (u.1.1 o s - go ρ w s) ≤ (crest Q ρ w - (kicked Q W ρ).pay w u - Q.toll u.2) / p := fun u => by
    rw [kicked_loss Q W hρ, add_sub_cancel_right, le_div_iff₀ p0, sum_mul]
    refine sum_le_sum fun o _ => ?_
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right (Q.rare _ o) (mul_nonneg (by positivity) (sum_nonneg fun _ _ => self_nonneg' _))
  have side : ∀ u : W × A, Worth (kicked Q W ρ) Y (crest Q ρ) (rays S ρ) univ (fine S m ρ Y) (23 * m ^ 2 * ((crest Q ρ w - (kicked Q W ρ).pay w u - Q.toll u.2) / p)) (∑ o, path Y (u.1.1 o - go ρ w)) := fun u =>
    .less (worth_sum univ fun o _ => path_worth Q W hm hS blind hY hρ (u.1.1 o - go ρ w) le_rfl) (posSemidef_sum _ fun o _ => sum_psd _ _ (by positivity)) (fun y => le_rfl) (by
      rw [← mul_sum]; exact mul_le_mul_of_nonneg_left (loss u) (by positivity))
  refine ⟨j, _, _, fun o o' => if o = o' then 0 else (4 : ℝ) • path Y (Q.ξ o' - Q.ξ o), fun o o' => if o = o' then 0 else 4 * (23 * m ^ 2 * (ρ / 2 * χ)), j0, j1, j2,
    .add (worth_scale (a := 4) (by norm_num) (side u)) (worth_scale (a := 4) (by norm_num) (side u')), fun o o' => ?_, fun o _ o' => .inr fun y => ?_, fun o h => (h (mem_univ o)).elim, ?_⟩
  · dsimp only
    split_ifs
    · exact .nought
    · exact worth_scale (by norm_num) (path_worth Q W hm hS blind hY hρ _ (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Q.far o o') (by positivity)) (by positivity)))
  · have fp : ∀ x : Fin S → k → ℝ, y ⬝ᵥ path Y x *ᵥ y = (Y ^ 2)⁻¹ * ∑ l : Fin S, (place x l ⬝ᵥ y) ^ 2 := fun x => by rw [path, form_sum]
    have one : ∀ (u : W × A) o, (Y ^ 2)⁻¹ * ∑ l : Fin S, (place (u.1.1 o - go ρ w) l ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ (∑ o, path Y (u.1.1 o - go ρ w)) *ᵥ y := fun u o => by
      rw [sum_mulVec, dotProduct_sum, ← fp]
      exact single_le_sum (f := fun o => y ⬝ᵥ path Y (u.1.1 o - go ρ w) *ᵥ y) (fun o _ => psd_form (sum_psd _ _ (by positivity)) y) (mem_univ o)
    have hE : (y ⬝ᵥ (if o = o' then 0 else (4 : ℝ) • path Y (Q.ξ o' - Q.ξ o)) *ᵥ y) = 4 * ((Y ^ 2)⁻¹ * ∑ l : Fin S, (place (Q.ξ o' - Q.ξ o) l ⬝ᵥ y) ^ 2) := by
      split_ifs with e
      · subst e; simp [place]
      · rw [smul_mulVec, dotProduct_smul, fp, smul_eq_mul]
    simp only [add_mulVec, dotProduct_add, smul_mulVec (4 : ℝ), dotProduct_smul (4 : ℝ), kicked_told, hE, smul_eq_mul]
    have h1 : ∑ l : Fin S, (place (u'.1.1 o' + Q.ξ o') l ⬝ᵥ y) ^ 2 ≤ 4 * ∑ l : Fin S, (place (u.1.1 o + Q.ξ o) l ⬝ᵥ y) ^ 2 + 4 * ∑ l : Fin S, (place (u.1.1 o - go ρ w) l ⬝ᵥ y) ^ 2 + 4 * ∑ l : Fin S, (place (u'.1.1 o' - go ρ w) l ⬝ᵥ y) ^ 2 + 4 * ∑ l : Fin S, (place (Q.ξ o' - Q.ξ o) l ⬝ᵥ y) ^ 2 := by
      simp only [mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun l _ => ?_
      have pa : ∀ x x' : Fin S → k → ℝ, place (x + x') l = place x l + place x' l := fun x x' => by have := place_add x x' 1 (l : ℕ); rwa [one_smul, one_smul] at this
      have e : place (u'.1.1 o' + Q.ξ o') (l : ℕ) = place (u.1.1 o + Q.ξ o) l - place (u.1.1 o - go ρ w) l + place (u'.1.1 o' - go ρ w) l + place (Q.ξ o' - Q.ξ o) l := by
        simp only [pa, ← place_sub]; abel
      rw [e, add_dotProduct, add_dotProduct, sub_dotProduct]
      exact four _ _ _ _
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ (Y ^ 2)⁻¹)
    have h3 := one u o
    have h4 := one u' o'
    linarith
  · set x := 4 * (23 * (m : ℝ) ^ 2 * (ρ / 2 * χ)) with hx
    have x0 : 0 ≤ x := by positivity
    have t0 := Q.toll_nn u.2
    have t0' := Q.toll_nn u'.2
    have h1 : ∀ o, ∑ o', j o o' * (if o = o' then 0 else x) ≤ G * (Q.toll u.2 + Q.toll u'.2) / p * x := fun o => by
      have : ∑ o', j o o' * (if o = o' then 0 else x) = (∑ o', if o = o' then 0 else j o o') * x := by
        rw [sum_mul]; exact Finset.sum_congr rfl fun o' _ => by split_ifs <;> simp
      rw [this]
      exact mul_le_mul_of_nonneg_right ((j3 o).trans (div_le_div_of_nonneg_right (Q.fair _ _ o) p0.le)) x0
    have h2 := sum_le_sum fun o (_ : o ∈ univ) => h1 o
    rw [sum_const, card_univ, nsmul_eq_mul] at h2
    have n := kicked_nn Q W hρ w u
    have n' := kicked_nn Q W hρ w u'
    have l := kicked_loss Q W hρ w u
    have l' := kicked_loss Q W hρ w u'
    set a := crest Q ρ w - (kicked Q W ρ).pay w u
    set a' := crest Q ρ w - (kicked Q W ρ).pay w u'
    have a1 : Q.toll u.2 ≤ a := by linarith
    have a1' : Q.toll u'.2 ≤ a' := by linarith
    refine (add_le_add le_rfl h2).trans ?_
    set g := (Fintype.card O : ℝ) * G * ρ * χ with hg
    have g0 : 0 ≤ g := by positivity
    have e : 4 * (23 * (m : ℝ) ^ 2 * ((a - Q.toll u.2) / p)) + 4 * (23 * (m : ℝ) ^ 2 * ((a' - Q.toll u'.2) / p)) + Fintype.card O * (G * (Q.toll u.2 + Q.toll u'.2) / p * x) = (m : ℝ) ^ 2 / p * (92 * (a - Q.toll u.2 + (a' - Q.toll u'.2)) + 46 * (g * (Q.toll u.2 + Q.toll u'.2))) := by rw [hx, hg]; field_simp; ring
    rw [e, show (46 + 23 * g) * (m : ℝ) ^ 2 / p * (4 * a + 2 * a') = (m : ℝ) ^ 2 / p * ((46 + 23 * g) * (4 * a + 2 * a')) by ring]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have g1 := mul_le_mul_of_nonneg_left (add_le_add a1 a1') g0
    have g2 : 0 ≤ g * a := mul_nonneg g0 (t0.trans a1)
    linarith

/-- **In a kicked chain there is one agent, not told how long it lives, that for every `N`, from every belief and mean, is within a constant times `1 + log N` of any agent.** `m` is one more than directions times courses. The others choose among the same ways: as `felt`, all that answer the kicks felt so far, and any stance. -/
theorem kicked_done [Nonempty k] [TopologicalSpace A] [TopologicalSpace.SeparableSpace A] (cr : ∀ o, Continuous fun α => Q.r α o) (ct : Continuous Q.toll) {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) (hS : 2 * m ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hχ : 0 ≤ χ) :
    ∃ act : ℕ → H → W × A, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ σ' : ℕ → H → W × A, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * (kicked Q W ρ).lose M (crest Q ρ) (run act N) N w h ≤ ENNReal.ofReal (15 * (1 + 276 * (2 + Fintype.card O * G * ρ * χ) * (m ^ 2 / p) * (1 + Real.log N))) * ∫⁻ w, M.bel h w * (kicked Q W ρ).lose M (crest Q ρ) σ' N w h := by
  have := Q.free
  have : Nonempty A := ⟨this⟩
  have A' := kicked_asks Q W hm hS blind hY hρ hχ
  have R := kicked_bends Q W hρ
  obtain ⟨j⟩ := ‹Nonempty k›
  have g0 : rays S ρ j ≠ 0 := fun e => by
    have := congrFun e j
    simp only [rays, Pi.single_eq_same, Pi.zero_apply] at this
    exact (Real.sqrt_pos.2 (reach_pos hρ (by omega))).ne' this
  have cp : ∀ l, Continuous fun u : Fin S → k → ℝ => place u l := fun l => continuous_finsetSum _ fun s _ => by split_ifs <;> fun_prop
  have cu : ∀ o, Continuous fun u : W × A => u.1.1 o := fun o => (continuous_apply o).comp (continuous_subtypeVal.comp continuous_fst)
  have cr' : ∀ o, Continuous fun u : W × A => Q.r u.2 o := fun o => (cr o).comp continuous_snd
  obtain ⟨η, act, h1, h2, h3⟩ := there_is_smooth M R A' g0 cr' (fun l o => (cp l).comp ((cu o).add continuous_const)) (by
    refine (continuous_finsetSum _ fun o _ => (cr' o).mul (Continuous.const_mul (continuous_finsetSum _ fun s _ => ?_) _)).add (ct.comp continuous_snd)
    have h := (continuous_apply s).comp (cu o)
    exact continuous_finsetSum _ fun i _ => ((continuous_apply i).comp h).mul ((continuous_apply i).comp h))
  refine ⟨act, h2, fun N hN σ' hσ' h => (by_done R A' hY h1 h2 h3 hN hσ' h).trans (le_of_eq ?_)⟩
  congr 2; ring
end Kicked

section Gusts
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ γ : ℝ} {S : ℕ}

/-- To which side a gust goes, if there is one. -/
def side : Option Bool → ℝ
  | none => 0
  | some b => if b then 1 else -1

/-- How likely the courses are by the stance `α`: a gust to either side, or none. -/
noncomputable def odds (α : ℝ) : Option Bool → ℝ
  | none => 1 / 2 - α / 4
  | some _ => 1 / 4 + α / 8

/-- **Gusts, more or fewer as is paid for.** An episode is still, or it is shaken by the kicks `x`, or by their opposite. For the toll `γ α` the agent is shaken with the chance `(2 + α) / 4` in place of a half. So the chance of the course hangs on the way, and a course that is shaken tells what a still one doesn't. -/
noncomputable def gusts (x : Fin S → k → ℝ) (hγ : 0 < γ) : Kicks k (Option Bool) (Set.Icc (0 : ℝ) 1) S (1 / 4) (1 / (4 * γ)) (4 * ∑ s, x s ⬝ᵥ x s) where
  r α := odds α
  ξ o := side o • x
  toll α := γ * α
  free := ⟨0, by simp⟩
  drift := 0
  p0 := by norm_num
  G0 := by positivity
  mr o := by cases o <;> simp only [odds] <;> fun_prop
  mtoll := by fun_prop
  rare α o := by obtain ⟨α, h0, h1⟩ := α; cases o <;> simp only [odds] <;> linarith
  one α := by simp only [Fintype.sum_option, Fintype.sum_bool, odds]; ring
  toll_nn α := mul_nonneg hγ.le α.2.1
  toll_free := by simp
  even α := by simp [Fintype.sum_option, odds, side]
  fair α α' o := by
    obtain ⟨α, h0, h1⟩ := α
    obtain ⟨α', h0', h1'⟩ := α'
    have e : 1 / (4 * γ) * (γ * α + γ * α') = (α + α') / 4 := by field_simp
    rw [e, abs_le]; cases o <;> simp only [odds] <;> constructor <;> linarith
  far o o' := by
    have e : ∀ s, ((side o' • x) s - (side o • x) s) ⬝ᵥ ((side o' • x) s - (side o • x) s) = (side o' - side o) ^ 2 * (x s ⬝ᵥ x s) := fun s => by
      simp only [Pi.smul_apply, ← sub_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring
    simp only [e, ← mul_sum]
    refine mul_le_mul_of_nonneg_right ?_ (sum_nonneg fun _ _ => self_nonneg' _)
    rcases o with _ | _ | _ <;> rcases o' with _ | _ | _ <;> norm_num [side]

/-- **The chance in the agent's own hand.** Among all the ways that answer the gusts as they are felt, and any chance of being shaken, there is one agent as near any other as before. -/
theorem gusts_done [Nonempty k] (x : Fin S → k → ℝ) (hγ : 0 < γ) {m : ℕ} (hm : 3 * Fintype.card k < m) (hS : 2 * m ≤ S) (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) :
    ∃ act : ℕ → H → felt (gusts x hγ).ξ × Set.Icc (0 : ℝ) 1, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ σ' : ℕ → H → felt (gusts x hγ).ξ × Set.Icc (0 : ℝ) 1, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * (kicked (gusts x hγ) (felt (gusts x hγ).ξ) ρ).lose M (crest (gusts x hγ) ρ) (run act N) N w h ≤ ENNReal.ofReal (15 * (1 + 1104 * m ^ 2 * (2 + 3 * (ρ / γ) * ∑ s, x s ⬝ᵥ x s) * (1 + Real.log N))) * ∫⁻ w, M.bel h w * (kicked (gusts x hγ) (felt (gusts x hγ).ξ) ρ).lose M (crest (gusts x hγ) ρ) σ' N w h := by
  have hx : 0 ≤ ∑ s, x s ⬝ᵥ x s := sum_nonneg fun _ _ => self_nonneg' _
  obtain ⟨act, h1, h2⟩ := kicked_done (gusts x hγ) (felt (gusts x hγ).ξ) (fun o => by cases o <;> simp only [gusts, odds] <;> fun_prop) (by simp only [gusts]; fun_prop) (m := m) (by simpa using hm) hS (felt_blind _) M hY hρ (by positivity)
  refine ⟨act, h1, fun N hN σ' hσ' h => (h2 N hN σ' hσ' h).trans (le_of_eq ?_)⟩
  have e : (Fintype.card (Option Bool) : ℝ) = 3 := by simp
  rw [e]; congr 2; field_simp; ring
end Gusts

end ByDoneChance
end Bamdp

#print axioms Bamdp.ByDoneChance.near_bayes_mean
#print axioms Bamdp.ByDoneChance.paid_shared
#print axioms Bamdp.ByDoneChance.done_gives
#print axioms Bamdp.ByDoneChance.done_paid
#print axioms Bamdp.ByDoneChance.by_done
#print axioms Bamdp.ByDoneChance.there_is
#print axioms Bamdp.ByDoneChance.there_is_smooth
#print axioms Bamdp.ByDoneChance.lost_asks
#print axioms Bamdp.ByDoneChance.coin_done
#print axioms Bamdp.ByDoneChance.kicked_asks
#print axioms Bamdp.ByDoneChance.kicked_done
#print axioms Bamdp.ByDoneChance.gusts_done
