import BamdpByDone
import Mathlib.Analysis.Matrix.Order

/-!
# Every linear-quadratic body in episodes is near the best there is

The body in episodes and the exact normal belief of `PricedEpisodes`. An episode starts anew from `x₀` and goes by `x (s + 1) = A x + B a + e`; each place pays `C x · v` with normal chance, less `x·Q x / 2` and `a·R a / 2`. `v` is hidden, all else is known. No draws, no imagined worlds. `d` is the number of keys (the length of `v`). All losses are in the mean over the belief at the start.

**In short.** Any `A`, `B`, `C`, any `Q ≥ 0`, `R > 0`. Set `b` episodes at once, `b` above `d (d + 1) / 2`, by the price of `ByDone`: what the block gives away by the mean, and what isn't known after it times the blocks done and one. That one agent isn't told how long it lives. For every number `R` of blocks, from every belief and mean, it loses no more than `351 + 324 log R + 6 b` times what ANY agent does in the same `R b` episodes, one that sets each of them by all it has met (`Moves.near_any`; `Linear.near_any` for any episode that is linear in its list of acts). Blocks are what the proof needs, and they cost up to `b / 2` in the first one (`blocks_dear` in `review/untilwrong/UntilWrongLinearEpisodes.lean`); the agent is better without (computed there). Whether the price would do as well one episode at a time isn't known; what is shown is that a single act isn't in the class (`lone_way`).

**1. One and the same square** (`loses_square`, `bends`).
* Where an episode is hangs linearly on the list `a` of its acts (`place_is`), so what `a` loses in the world `w` is just `(a - a_w)·H (a - a_w) / 2`, with ONE `H` for all `w`. So the best pay is a square, `κ = 1`, and `D = K H⁻¹ Kᵀ` (`bend_is`), `K` what the sum of the paid places gains by the acts.
* `H > 0` by `R > 0` alone. `B` may have no inverse, and an act may reach what is paid only later (`placeSpeed`, `late_act`).

**2. Strays on top** (`both_sides`, `hidden`, `blocks_ask`).
* A stray `θ e` to both sides of ANY list: in the mean of the two it costs just `θ²` times what it costs by itself, and tells just `θ²` times what it tells by itself. What is crossed goes.
* But an agent by price takes one way, not the mean of two, and the doubt is convex: the mean of the two doubts is above the doubt at the mean telling, by as much as is to be won. So the crossed part has to go within what is set at once.
* Over a block it does. What a stray crosses is a table over pairs of keys, `d (d + 1) / 2` numbers, linear in the episode's list; so with more episodes than that there is a pattern of sizes over them that hides it, whatever the lists are. The same with more episodes than `|α| + 1`, `|α|` the numbers in a list (`Enough`: either will do). With the sign taken for the cost's sake the block is in the class `Asks` of `ByDone`, with `c = 1`.
* `b` doesn't hang on the length of the episode, nor on how many places or acts there are. One key: pairs.

**3. Rivals that set each episode** (`free_rivals`).
* `ByDone` gives the bound against rivals that hold blocks too. Here the test is put on each episode of the rival, by the falls at the start of the agent's block. From the second block on that costs a factor; the first block is held at the belief of the start, and that is the `6 b`, since any agent loses the first doubt once.
* This is for any body of sure moves, not just these: an agent of blocks whose price is paid (`λ`) and that gives away no more than `β` times what it doesn't know is within `(κ + β) (9 (1 + λ (κ + β)) + 2 b)` of any agent.

**4. One act, one episode at a time** (`lone_way`). One act that sets the paid place, and every direction as little known as the next. What isn't known after the act hangs on its size alone, so the act of the same size along the mean is better than any other, at any count of episodes done, however dear the rest. So strays can't be put on top there one at a time.
* That is one belief and not a whole life. Computed, not proved (two directions, the mean held where it is): after an act along the mean that axis is known better, and from then on the price does ask across it, from the second episode on where little was known at first. So this breaks the way of proof for single episodes. It doesn't show that the agent without blocks is bad.

**5. Kicks.** With kicks known once they fall, the square, `κ = 1` and both sides hold as they are in each course (`O`; the chance of a course doesn't hang on the list). Two things break.
* What the best place tells hangs on the kicks, and no one `F` stands for it (`kicks_break`). By hand: for lists that could be mended by a test that takes `F` by course.
* The pattern is set before the kicks fall, and the two episodes it plays off have different kicks. What is crossed then goes only in the mean, and the convex doubt pays for the rest. How much isn't known here.

What it does not say.
* A way is a list set before the episode, for the agent and for its rivals. None changes its acts within an episode by the pay it reads there.
* `v` alone is hidden: not `A`, `B`, `C`, `Q`, `R`. The chance in the pay is normal and of known size.
* The numbers are for `R b` episodes, whole blocks. A rest isn't treated.
* Not that the log is needed, nor that `b` must be so large: with more acts than keys, one episode can do in a chain (`chain_asks`).
* Not how the best by the price is computed. The agent is found as in `ByDone`, through a list of all blocks.
* The losses of a block are those of its `b` episodes (`block_pay`), and it reads the same keys. That an agent of blocks is an agent of single episodes that remembers its plan is by hand.
* No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace LinearEpisodes
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone
local notation "sure" => PricedEpisodes.doubt

/-! ### Episodes that are linear in the list of their acts -/

section Linear
variable {k α O : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] {L : ℕ} {Y : ℝ}

/-- **An episode that is linear in the list of its acts.** `a`: all numbers the way sets. The place that is paid at `l` in the course `o` is `c l o + Z l o a`; the list costs `a·H a / 2 + q·a + f`. The chance `p` of a course doesn't hang on the way. -/
structure Linear (k α O : Type*) [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] where
  p : O → ℝ
  nn : ∀ o, 0 ≤ p o
  one : ∑ o, p o = 1
  c : ℕ → O → k → ℝ
  Z : ℕ → O → Matrix k α ℝ
  H : Matrix α α ℝ
  pos : H.PosDef
  q : α → ℝ
  f : ℝ

namespace Linear
variable (E : Linear k α O)

noncomputable def body (L : ℕ) : Body k (α → ℝ) O L where
  p _ o := E.p o
  key l a o := E.c l o + E.Z l o *ᵥ a
  fare a := 1 / 2 * (a ⬝ᵥ E.H *ᵥ a) + E.q ⬝ᵥ a + E.f
  nn _ := E.nn
  one _ := E.one
  mp _ := measurable_const
  mkey _ _ := measurable_const.add (meas_mulVec measurable_const measurable_id)
  mfare := ((meas_dot measurable_id (meas_mulVec measurable_const measurable_id)).const_mul _).add (meas_dot measurable_const measurable_id) |>.add_const _

/-- What the sum of the places gains by the list. -/
def slope (L : ℕ) : Matrix k α ℝ := ∑ o, E.p o • ∑ l ∈ range L, E.Z l o
/-- What comes anyhow. -/
def rest (L : ℕ) : k → ℝ := ∑ o, E.p o • ∑ l ∈ range L, E.c l o

/-- The best list for the world `w`. -/
noncomputable def best (L : ℕ) (w : k → ℝ) : α → ℝ := E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ w - E.q)
/-- The most an episode can pay. -/
noncomputable def peak (L : ℕ) (w : k → ℝ) : ℝ := (E.body L).pay w (E.best L w)

variable {E}
lemma keys_is (a : α → ℝ) : (E.body L).keys a = E.rest L + E.slope L *ᵥ a := by
  simp only [Body.keys, body, rest, slope, sum_add_distrib, smul_add, sum_mulVec, smul_mulVec]

lemma pay_is (w : k → ℝ) (a : α → ℝ) : (E.body L).pay w a = E.rest L ⬝ᵥ w - E.f + ((E.slope L)ᵀ *ᵥ w - E.q) ⬝ᵥ a - 1 / 2 * (a ⬝ᵥ E.H *ᵥ a) := by
  rw [Body.pay, keys_is, add_dotProduct, sub_dotProduct, mulVec_transpose, ← dotProduct_mulVec, dotProduct_comm (E.slope L *ᵥ a) w]
  simp only [body]; ring

lemma best_is (w : k → ℝ) : E.H *ᵥ E.best L w = (E.slope L)ᵀ *ᵥ w - E.q := (undo E.pos _).1

/-- **What a list loses is one and the same square, whatever the world.** -/
theorem loses_square (w : k → ℝ) (a : α → ℝ) : E.peak L w - (E.body L).pay w a = 1 / 2 * ((a - E.best L w) ⬝ᵥ E.H *ᵥ (a - E.best L w)) := by
  rw [peak, pay_is, pay_is, ← best_is, mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, form_swap E.pos.1 (E.best L w) a, dotProduct_comm (E.H *ᵥ _) a, dotProduct_comm (E.H *ᵥ _) (E.best L w)]
  ring

lemma form_nn (x : α → ℝ) : 0 ≤ x ⬝ᵥ E.H *ᵥ x := form_nonneg E.pos x

lemma pay_le (w : k → ℝ) (a) : (E.body L).pay w a ≤ E.peak L w := by
  have := E.loses_square (L := L) w a; have := form_nn (E := E) (a - E.best L w); linarith

/-- The best pay is a square. -/
lemma peak_is (v m : k → ℝ) : E.peak L v = E.peak L m + (E.body L).keys (E.best L m) ⬝ᵥ (v - m) + 1 / 2 * (((E.slope L)ᵀ *ᵥ (v - m)) ⬝ᵥ E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ (v - m))) := by
  have h1 := E.loses_square (L := L) v (E.best L m)
  have h2 : E.best L m - E.best L v = -(E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ (v - m))) := by rw [best, best, ← mulVec_sub, ← mulVec_neg, mulVec_sub (E.slope L)ᵀ]; congr 1; abel
  rw [h2, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg, (undo E.pos _).1, dotProduct_comm] at h1
  have h3 : (E.body L).pay v (E.best L m) = E.peak L m + (E.body L).keys (E.best L m) ⬝ᵥ (v - m) := by rw [peak, Body.pay, Body.pay, dotProduct_sub]; ring
  linarith

/-- The bend `D = K H⁻¹ Kᵀ`, `K` the slope, as a sum of squares: `H⁻¹ = Cᵀ C`. -/
lemma has_root (E : Linear k α O) : ∃ C : Matrix α α ℝ, E.H⁻¹ = Cᵀ * C := by
  open scoped MatrixOrder in
  obtain ⟨C, h⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 E.pos.inv.posSemidef.nonneg
  exact ⟨C, by rw [h, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]⟩
noncomputable def root (E : Linear k α O) : Matrix α α ℝ := Classical.choose E.has_root
lemma root_is : E.H⁻¹ = E.rootᵀ * E.root := Classical.choose_spec E.has_root
noncomputable def bend (E : Linear k α O) (L : ℕ) (i : α) : k → ℝ := (E.root * (E.slope L)ᵀ) i

lemma bend_sq (y : k → ℝ) : ∑ i, (E.bend L i ⬝ᵥ y) ^ 2 = ((E.slope L)ᵀ *ᵥ y) ⬝ᵥ E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ y) := by
  rw [root_is, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, mulVec_mulVec]
  exact Finset.sum_congr rfl fun i _ => by rw [sq]; rfl

/-- `D = K H⁻¹ Kᵀ`. -/
lemma bend_is : ∑ i, vecMulVec (E.bend L i) (E.bend L i) = E.slope L * E.H⁻¹ * (E.slope L)ᵀ := by
  rw [root_is]
  ext i j
  simp only [Matrix.sum_apply, vecMulVec_apply, bend]
  rw [show E.slope L * (E.rootᵀ * E.root) * (E.slope L)ᵀ = (E.root * (E.slope L)ᵀ)ᵀ * (E.root * (E.slope L)ᵀ) by rw [transpose_mul, transpose_transpose]; simp only [Matrix.mul_assoc]]
  rfl

/-- **It bends evenly**: `κ = 1`. Any chances. -/
theorem bends : Bends (E.body L) (E.peak L) (E.bend L) 1 where
  hκ := le_rfl
  mtop := by
    have : E.peak L = fun v => E.peak L 0 + (E.body L).keys (E.best L 0) ⬝ᵥ v + 1 / 2 * ∑ i, (E.bend L i ⬝ᵥ v) ^ 2 := by
      funext v; rw [peak_is v 0, sub_zero, bend_sq]
    rw [this]
    exact ((meas_dot measurable_const measurable_id).const_add _).add ((Finset.measurable_sum _ fun i _ => (meas_dot measurable_const measurable_id).pow_const 2).const_mul _)
  up := pay_le
  low m := ⟨_, fun v => by rw [bend_sq]; exact (peak_is v m).ge⟩
  high m := ⟨_, fun v => by rw [bend_sq, one_mul]; exact (peak_is v m).le⟩

/-- **What a list tells beside the best one for `w`**, in the course `o`. -/
noncomputable def beside (E : Linear k α O) (Y : ℝ) (L : ℕ) (w : k → ℝ) (a : α → ℝ) (o : O) : Matrix k k ℝ := LeastPlan.apart (E.body L) Y (E.best L w) a o

lemma key_sub (l a b o) : (E.body L).key l a o - (E.body L).key l b o = E.Z l o *ᵥ (a - b) := by simp only [body, mulVec_sub]; abel

lemma beside_is (w a o) : E.beside Y L w a o = ∑ l ∈ range L, (Y ^ 2)⁻¹ • vecMulVec (E.Z l o *ᵥ (a - E.best L w)) (E.Z l o *ᵥ (a - E.best L w)) := by
  simp only [beside, LeastPlan.apart, key_sub]

/-- What is crossed between two lists. -/
noncomputable def crossed (E : Linear k α O) (Y : ℝ) (L : ℕ) (a d : α → ℝ) (o : O) : Matrix k k ℝ :=
  ∑ l ∈ range L, (Y ^ 2)⁻¹ • (vecMulVec ((E.body L).key l a o) (E.Z l o *ᵥ d) + vecMulVec (E.Z l o *ᵥ d) ((E.body L).key l a o))

/-- What a stray `t d` on top of the list `a` tells. -/
lemma told_stray (a d : α → ℝ) (t : ℝ) (o) : (E.body L).told Y L (a + t • d) o = (E.body L).told Y L a o + t • E.crossed Y L a d o + t ^ 2 • ∑ l ∈ range L, (Y ^ 2)⁻¹ • vecMulVec (E.Z l o *ᵥ d) (E.Z l o *ᵥ d) := by
  simp only [Body.told, crossed, smul_sum, ← sum_add_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  have e : (E.body L).key l (a + t • d) o = (E.body L).key l a o + t • (E.Z l o *ᵥ d) := by simp only [body, mulVec_add, mulVec_smul]; abel
  rw [e, add_vecMulVec, vecMulVec_add, vecMulVec_add]
  simp only [smul_vecMulVec, vecMulVec_smul, smul_add, smul_smul]
  have e1 : (Y ^ 2)⁻¹ * (t * t) = t ^ 2 * (Y ^ 2)⁻¹ := by ring
  have e2 : (Y ^ 2)⁻¹ * t = t * (Y ^ 2)⁻¹ := by ring
  rw [e1, e2]; abel

/-- **A stray on top of any way, to both sides**: by any mean `m`, on top of any list `a`, the two together cost beside `a` just `t²` times what `u` loses in `w`, and tell beside `a` just `t²` times what `u` tells there beside the best. -/
theorem both_sides (m w : k → ℝ) (a u : α → ℝ) (t : ℝ) (o) :
    ((E.peak L m - (E.body L).pay m (a + t • (u - E.best L w))) + (E.peak L m - (E.body L).pay m (a + (-t) • (u - E.best L w)))) / 2 = (E.peak L m - (E.body L).pay m a) + t ^ 2 * (E.peak L w - (E.body L).pay w u) ∧
    (1 / 2 : ℝ) • ((E.body L).told Y L (a + t • (u - E.best L w)) o + (E.body L).told Y L (a + (-t) • (u - E.best L w)) o) = (E.body L).told Y L a o + t ^ 2 • E.beside Y L w u o := by
  constructor
  · rw [E.loses_square w u]
    generalize u - E.best L w = d
    simp only [pay_is, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    ring
  · rw [told_stray, told_stray, beside_is, neg_sq]; module

/-- Sure moves: it stands beside the best place. -/
theorem beside_sure (o₀ : O) (ho : ∀ o, o = o₀) : Beside (E.body L) Y (fun w => (E.body L).told Y L (E.best L w) o₀) (E.beside Y L) := beside_best _ o₀ ho _
end Linear
end Linear

/-! ### Blocks: some episodes set at once -/

section Block
variable {k ι H U : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] {L b R : ℕ} {Y κ lam β s : ℝ}

lemma sum_blocks {X : Type*} [AddCommMonoid X] (f : ℕ → ℕ → X) (L b : ℕ) : ∑ l ∈ range (b * L), f (l % L) (l / L) = ∑ i ∈ range b, ∑ l ∈ range L, f l i := by
  rcases Nat.eq_zero_or_pos L with rfl | hL
  · simp
  induction b with
  | zero => simp
  | succ b ih =>
    rw [Nat.succ_mul, sum_range_add, ih, sum_range_succ]
    refine congrArg _ (Finset.sum_congr rfl fun l hl => ?_)
    have hl := mem_range.1 hl
    rw [Nat.mul_comm b L, Nat.mul_add_mod, Nat.mod_eq_of_lt hl, Nat.mul_add_div hL, Nat.div_eq_of_lt hl, add_zero]

/-- **`b` episodes as one**: `u i` is the way of the `i`th, and all are set at the start. -/
noncomputable def block (B : Body k U Unit L) (b : ℕ) : Body k (ℕ → U) Unit (b * L) where
  p _ _ := 1
  key l u o := B.key (l % L) (u (l / L)) o
  fare u := ∑ i ∈ range b, B.fare (u i)
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := (B.mkey _ _).comp (measurable_pi_apply _)
  mfare := Finset.measurable_sum _ fun i _ => B.mfare.comp (measurable_pi_apply i)

variable {B : Body k U Unit L}
lemma sure_p (u : U) : B.p u () = 1 := by simpa using B.one u

lemma block_pay (w : k → ℝ) (u : ℕ → U) : (block B b).pay w u = ∑ i ∈ range b, B.pay w (u i) := by
  have h : (block B b).keys u = ∑ i ∈ range b, B.keys (u i) := by
    simp only [Body.keys, univ_unique, sum_singleton, PUnit.default_eq_unit, sure_p, one_smul]
    exact sum_blocks (fun l i => B.key l (u i) ()) L b
  simp only [Body.pay, h, sum_dotProduct, sum_sub_distrib]; rfl

lemma block_told (u : ℕ → U) : (block B b).told Y (b * L) u () = ∑ i ∈ range b, B.told Y L (u i) () :=
  sum_blocks (fun l i => (Y ^ 2)⁻¹ • vecMulVec (B.key l (u i) ()) (B.key l (u i) ())) L b

lemma wider {c : ℝ} (hc : 0 ≤ c) (g : ι → k → ℝ) (P : Matrix k k ℝ) : PricedEpisodes.doubt (fun l => √c • g l) P = c * PricedEpisodes.doubt g P := by
  have e : ∀ l, (√c • g l) ⬝ᵥ P⁻¹ *ᵥ (√c • g l) = c * (g l ⬝ᵥ P⁻¹ *ᵥ g l) := fun l => by
    rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.mul_self_sqrt hc]
  simp only [PricedEpisodes.doubt, e, ← mul_sum]; ring

/-- Blocks bend as episodes do. -/
lemma block_bends {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} (R : Bends B top g κ) : Bends (block B b) (fun w => b * top w) (fun l => √(b : ℝ) • g l) κ where
  hκ := R.hκ
  mtop := R.mtop.const_mul _
  up v u := by rw [block_pay]; exact (sum_le_sum fun i _ => R.up v (u i)).trans (by simp)
  low m := by
    obtain ⟨x, hx⟩ := R.low m
    refine ⟨(b : ℝ) • x, fun v => ?_⟩
    have := mul_le_mul_of_nonneg_left (hx v) (Nat.cast_nonneg (α := ℝ) b)
    simp only [smul_dotProduct, smul_eq_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) b), ← mul_sum]; linarith
  high m := by
    obtain ⟨x, hx⟩ := R.high m
    refine ⟨(b : ℝ) • x, fun v => ?_⟩
    have := mul_le_mul_of_nonneg_left (hx v) (Nat.cast_nonneg (α := ℝ) b)
    simp only [smul_dotProduct, smul_eq_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) b), ← mul_sum]; linarith

/-- What the ways of a block tell beside the best place. -/
def besides (Δ : (k → ℝ) → U → Unit → Matrix k k ℝ) (b : ℕ) (w : k → ℝ) (u : ℕ → U) (o : Unit) : Matrix k k ℝ := ∑ i ∈ range b, Δ w (u i) o

lemma under_sum {T T' : ℕ → Matrix k k ℝ} (n : ℕ) (h : ∀ i, Under (T i) (T' i)) : Under (∑ i ∈ range n, T i) (∑ i ∈ range n, T' i) := fun y => by
  simp only [sum_mulVec, dotProduct_sum]; exact sum_le_sum fun i _ => h i y

lemma block_beside {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → Unit → Matrix k k ℝ} (D : Beside B Y F Δ) : Beside (block B b) Y (fun w => (b : ℝ) • F w) (besides Δ b) where
  psd w u o := posSemidef_sum _ fun i _ => D.psd w (u i) o
  more w u o := by
    have h := under_sum b fun i => D.more w (u i) ()
    rw [block_told]
    simp only [sum_add_distrib, ← smul_sum, sum_const, card_range] at h
    rwa [← Nat.cast_smul_eq_nsmul ℝ] at h
  less w u o := by
    have h := under_sum b fun i => D.less w (u i) ()
    rw [block_told]
    simp only [sum_add_distrib, ← smul_sum, sum_const, card_range] at h
    rwa [← Nat.cast_smul_eq_nsmul ℝ] at h

lemma fall_wider {c : ℝ} (hc : 0 ≤ c) (g : ι → k → ℝ) (P : Matrix k k ℝ) : fall (fun l => √c • g l) P = c • fall g P := by
  have e : ∀ l, vecMulVec (P⁻¹ *ᵥ (√c • g l)) (P⁻¹ *ᵥ (√c • g l)) = c • vecMulVec (P⁻¹ *ᵥ g l) (P⁻¹ *ᵥ g l) := fun l => by
    rw [mulVec_smul, smul_vecMulVec, vecMulVec_smul, smul_smul, Real.mul_self_sqrt hc]
  simp only [fall, e, ← smul_sum]; rw [smul_comm]

lemma fall_nn {g : ι → k → ℝ} (P : Matrix k k ℝ) {T : Matrix k k ℝ} (hT : T.PosSemidef) : 0 ≤ (fall g P * T).trace := by
  rw [fall_asks]; exact mul_nonneg (by norm_num) (sum_nonneg fun l _ => psd_form hT _)
end Block

/-! ### Rivals that set each episode by itself -/

section Free
variable {k ι H U : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] {L b R : ℕ} {Y κ lam β s : ℝ}
variable {B : Body k U Unit L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → Unit → Matrix k k ℝ} {σ : ℕ → H → ℕ → U} {σ' : ℕ → H → U}

/-- The arithmetic. -/
lemma free_arith {V V' W S K l : ℝ} {b : ℝ} (hV' : 0 ≤ V') (hK : 1 ≤ K) (hl : 0 ≤ l) (hb : 0 ≤ b)
    (h1 : ∀ s, 0 ≤ s → 0 ≤ 2 * s - 8 * s ^ 2 → (2 * s - 8 * s ^ 2) * W ≤ (1 + 2 * l * s ^ 2) * V' + 8 * l * s ^ 2 * V + 8 * s ^ 2 * (b * S)) (h2 : V ≤ K * (b * S + W)) (h3 : S ≤ V') : V ≤ K * (9 * (1 + l * K) + 2 * b) * V' := by
  have hK0 : 0 < K := by linarith
  have q0 : 0 ≤ l * K := by positivity
  set s := 1 / (8 * (1 + l * K)) with hs
  have s0 : 0 < s := by positivity
  have s1 : 8 * s * (1 + l * K) = 1 := by rw [hs]; field_simp
  have s2 : s ≤ 1 / 8 := by nlinarith
  have h4 := h1 s s0.le (by nlinarith)
  have h5 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 8 * l * s ^ 2)
  have h6 : s * W ≤ (1 + 2 * l * s ^ 2) * V' + s * (b * S) := by
    have e1 : 8 * l * s ^ 2 * (K * (b * S + W)) = (s - 8 * s ^ 2) * (b * S + W) := by linear_combination s * (b * S + W) * s1
    rw [e1] at h5; linarith
  have h7 : 2 * l * s ^ 2 ≤ s := by
    have : l ≤ l * K := le_mul_of_one_le_right hl hK
    nlinarith [mul_nonneg s0.le hl]
  have h8 : s * W ≤ s * ((8 * (1 + l * K) + 1) * V' + b * S) := by
    have h9 := mul_le_mul_of_nonneg_right h7 hV'
    have e : s * ((8 * (1 + l * K) + 1) * V' + b * S) = V' + s * V' + s * (b * S) := by linear_combination V' * s1
    rw [e]; linarith
  have h9 := le_of_mul_le_mul_left h8 s0
  have h10 : b * S ≤ b * V' := mul_le_mul_of_nonneg_left h3 hb
  have h11 : b * S + W ≤ (9 * (1 + l * K) + 2 * b) * V' := by
    have := mul_nonneg q0 hV'
    nlinarith
  calc V ≤ K * (b * S + W) := h2
    _ ≤ K * ((9 * (1 + l * K) + 2 * b) * V') := mul_le_mul_of_nonneg_left h11 hK0.le
    _ = _ := by ring

/-- What isn't known from the second block on, against a rival that sets each episode, along one life. -/
lemma free_floor (D : Beside B Y F Δ) (hF : ∀ w, (F w).PosSemidef) (hY : 0 < Y) (hb : 0 < b) (w : k → ℝ) {n : ℕ} (hn : R = n + 1) {h : H} {r : ℕ → H} (hr : Life (block B b) M σ R h r)
    (hp : Paid (block B b) M (fun w => b * top w) (fun l => √(b : ℝ) • g l) (besides Δ b) lam σ R h) :
    (2 * s - 8 * s ^ 2) * ∑ m ∈ range n, (b : ℝ) * sure g (M.C (r m))⁻¹ - 8 * lam * s ^ 2 * ∑ m ∈ range R, ((b : ℝ) * top w - (block B b).pay w (σ m (r m))) - 8 * s ^ 2 * (b * sure g (M.C h)⁻¹) ≤
    ∑ μ ∈ range (R * b), ((if μ / b < n then 2 * s * sure g (M.C (r (μ / b)))⁻¹ else 0) -
      (((if μ / b < n then s ^ 2 else 0) • fall g (M.C (r (μ / b)))⁻¹) * ((M.C h)⁻¹ + (2 * (R * b - 1 - μ : ℕ) : ℝ) • F w)).trace) := by
  subst hn
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  have e0 : r n = h := hr.1
  have own := own_life (lam := lam) (top := fun w => (b : ℝ) * top w) (g := fun l => √(b : ℝ) • g l) (σ := σ) (block_beside (b := b) D) hY w (n + 1) h r hr fun j hj o => hp r hr j hj w (σ j (r j)) o
  simp only [wider b0.le, fall_wider b0.le] at own
  have fF : ∀ m, 0 ≤ (fall g (M.C (r m))⁻¹ * F w).trace := fun m => fall_nn _ (hF w)
  have fC : ∀ m, 0 ≤ (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace := fun m => fall_nn _ (M.pos h).inv.posSemidef
  have h1 : ∀ μ ∈ range ((n + 1) * b), (if μ / b < n then 1 else 0) * (2 * s * sure g (M.C (r (μ / b)))⁻¹ - s ^ 2 * ((fall g (M.C (r (μ / b)))⁻¹ * (M.C h)⁻¹).trace + 4 * ((n - μ / b : ℕ) : ℝ) * b * (fall g (M.C (r (μ / b)))⁻¹ * F w).trace)) ≤
      ((if μ / b < n then 2 * s * sure g (M.C (r (μ / b)))⁻¹ else 0) - (((if μ / b < n then s ^ 2 else 0) • fall g (M.C (r (μ / b)))⁻¹) * ((M.C h)⁻¹ + (2 * ((n + 1) * b - 1 - μ : ℕ) : ℝ) • F w)).trace) := fun μ hμ => by
    set m := μ / b with hm
    split_ifs with hmR
    · have h3 : (((n + 1) * b - 1 - μ : ℕ) : ℝ) ≤ 2 * (((n - m : ℕ) : ℝ) * (b : ℝ)) := by
        have h4 : b * m ≤ μ := Nat.mul_div_le μ b
        have h5 : (n + 1) * b - 1 - μ ≤ 2 * ((n - m) * b) := by
          obtain ⟨x, hx⟩ : ∃ x, n = m + (x + 1) := ⟨n - m - 1, by omega⟩
          have e1 : (n + 1) * b = b * m + b + x * b + b := by rw [hx]; ring
          have e2 : n - m = x + 1 := by omega
          have e3 : 2 * ((x + 1) * b) = 2 * (x * b) + 2 * b := by ring
          rw [e2, e3, e1]; omega
        exact_mod_cast h5
      have h6 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h3 (fF m)) (sq_nonneg s)
      simp only [smul_mul_assoc, mul_add, trace_smul, trace_add, mul_smul_comm, smul_eq_mul, one_mul]
      linarith
    · simp
  refine le_trans ?_ (sum_le_sum h1)
  rw [sum_blocks (fun _ m => (if m < n then (1 : ℝ) else 0) * (2 * s * sure g (M.C (r m))⁻¹ - s ^ 2 * ((fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace + 4 * ((n - m : ℕ) : ℝ) * b * (fall g (M.C (r m))⁻¹ * F w).trace))) b (n + 1)]
  simp only [sum_const, card_range, nsmul_eq_mul]
  have h2 : ∑ m ∈ range (n + 1), (b : ℝ) * ((if m < n then (1 : ℝ) else 0) * (2 * s * sure g (M.C (r m))⁻¹ - s ^ 2 * ((fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace + 4 * ((n - m : ℕ) : ℝ) * b * (fall g (M.C (r m))⁻¹ * F w).trace))) =
      2 * s * ∑ m ∈ range n, (b : ℝ) * sure g (M.C (r m))⁻¹ - s ^ 2 * ∑ m ∈ range n, ((b : ℝ) * (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace + 4 * ((n - m : ℕ) : ℝ) * b * (b * (fall g (M.C (r m))⁻¹ * F w).trace)) := by
    rw [sum_range_succ, ite_eq_right (lt_irrefl n), zero_mul, mul_zero, add_zero, mul_sum, mul_sum, ← sum_sub_distrib]
    refine Finset.sum_congr rfl fun m hm => ?_
    rw [ite_eq_left (mem_range.1 hm)]; ring
  have h3 : ∑ m ∈ range n, ((b : ℝ) * (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace + 4 * ((n - m : ℕ) : ℝ) * b * (b * (fall g (M.C (r m))⁻¹ * F w).trace)) ≤
      2 * ∑ m ∈ range (n + 1), ((b • fall g (M.C (r m))⁻¹) * ((4 : ℝ) • (M.C h)⁻¹ + (2 * (n + 1 - 1 - m : ℕ) : ℝ) • ((b : ℝ) • F w))).trace := by
    rw [mul_sum, sum_range_succ]
    refine le_add_of_le_of_nonneg (sum_le_sum fun m _ => ?_) ?_
    · have p := mul_nonneg b0.le (fC m)
      rw [← Nat.cast_smul_eq_nsmul ℝ, Nat.add_sub_cancel]
      simp only [smul_mul_assoc, mul_add, trace_smul, trace_add, mul_smul_comm, smul_eq_mul]; nlinarith
    · have p := mul_nonneg b0.le (fC n)
      rw [← Nat.cast_smul_eq_nsmul ℝ, Nat.add_sub_cancel, Nat.sub_self]
      simp only [smul_mul_assoc, mul_add, trace_smul, trace_add, mul_smul_comm, smul_eq_mul, Nat.cast_zero, mul_zero, zero_mul, add_zero]; linarith
  rw [h2]
  simp only [← Nat.cast_smul_eq_nsmul ℝ] at h3
  have h4 := mul_le_mul_of_nonneg_left (h3.trans (mul_le_mul_of_nonneg_left own zero_le_two)) (sq_nonneg s)
  rw [sum_range_succ (fun m => (b : ℝ) * sure g (M.C (r m))⁻¹), e0] at h4
  linarith

/-- **An agent of blocks against rivals that set each episode by all they have met**, in any body of sure moves. If, as an agent of blocks, its price is paid (`λ`) and it gives away no more than `β` times what it doesn't know, it loses no more than `(κ + β) (9 (1 + λ (κ + β)) + 2 b)` times what ANY agent does in as many episodes. The `2 b` is for the first block, held at the belief of the start. -/
theorem free_rivals (RB : Bends B top g κ) (D : Beside B Y F Δ) (hF : ∀ w, (F w).PosSemidef) (hY : 0 < Y) (hb : 0 < b) (hR : 0 < R) (hl : 0 ≤ lam) (hβ : 0 ≤ β) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) {h : H}
    (hp : Paid (block B b) M (fun w => b * top w) (fun l => √(b : ℝ) • g l) (besides Δ b) lam σ R h)
    (hg : given (block B b) M (fun w => b * top w) σ R h ≤ ENNReal.ofReal β * unknown (block B b) M (fun l => √(b : ℝ) • g l) σ R h) :
    ∫⁻ w, M.bel h w * (block B b).lose M (fun w => b * top w) σ R w h ≤
      ENNReal.ofReal ((κ + β) * (9 * (1 + lam * (κ + β)) + 2 * b)) * ∫⁻ w, M.bel h w * B.lose M top σ' (R * b) w h := by
  obtain ⟨n, hn⟩ : ∃ n, R = n + 1 := ⟨R - 1, by omega⟩
  have b1 : (0 : ℝ) < b := by exact_mod_cast hb
  set BB := block B b with hBB
  have RBB : Bends BB (fun w => (b : ℝ) * top w) (fun l => √(b : ℝ) • g l) κ := block_bends RB
  set S := fun h => sure g (M.C h)⁻¹ with hS
  have S0 : ∀ h, 0 ≤ S h := fun h => sure_nn h
  have eS : ∀ h, sure (fun l => √(b : ℝ) • g l) (M.C h)⁻¹ = b * S h := fun h => wider b1.le _ _
  set V := ∫⁻ w, M.bel h w * BB.lose M (fun w => (b : ℝ) * top w) σ R w h with hV
  set V' := ∫⁻ w, M.bel h w * B.lose M top σ' (R * b) w h with hV'
  set fW : ℕ → (k → ℝ) → H → ℝ≥0∞ := fun m _ h => if m < n then ENNReal.ofReal (b * S h) else 0 with hfW
  set W := ∫⁻ w, M.bel h w * count BB M fW σ R w h with hW
  set U := unknown BB M (fun l => √(b : ℝ) • g l) σ R h with hU
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have mb := M.bel_meas h
  have mS : Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (b * S p.2) := ((doubt_meas (g := g) (M := M)).comp measurable_snd |>.const_mul _).ennreal_ofReal
  have mW : ∀ m, Measurable fun p : (k → ℝ) × H => fW m p.1 p.2 := fun m => by simp only [hfW]; split_ifs; exacts [mS, measurable_const]
  have mcW : Measurable fun w => M.bel h w * count BB M fW σ R w h := mb.mul ((count_meas BB M mW hσ R).comp mh)
  have ml : Measurable fun w => M.bel h w * BB.lose M (fun w => (b : ℝ) * top w) σ R w h := mb.mul ((BB.lose_meas M RBB.mtop hσ R).comp mh)
  -- the first block apart
  have U1 : U ≤ ENNReal.ofReal (b * S h) + W := by
    have h1 : ∀ w, count BB M (fun _ _ h => ENNReal.ofReal (sure (fun l => √(b : ℝ) • g l) (M.C h)⁻¹)) σ R w h ≤ ENNReal.ofReal (b * S h) + count BB M fW σ R w h := fun w => by
      have := count_lives BB M (σ := σ) (f := fun _ _ h => ENNReal.ofReal (sure (fun l => √(b : ℝ) • g l) (M.C h)⁻¹)) (g := fW) hY w (ENNReal.ofReal (b * S h)) R 0 0 h fun r hr => by
        have e : r n = h := by rw [hn] at hr; exact hr.1
        rw [zero_add, add_zero, hn, sum_range_succ, sum_range_succ, e, eS, add_comm]
        refine add_le_add le_rfl (le_trans (le_of_eq ?_) (self_le_add_right _ _))
        exact Finset.sum_congr rfl fun m hm => by simp only [hfW]; rw [eS, ite_eq_left (mem_range.1 hm)]
      simpa using this
    calc U ≤ ∫⁻ w, (M.bel h w * ENNReal.ofReal (b * S h) + M.bel h w * count BB M fW σ R w h) := lintegral_mono fun w => by rw [← mul_add]; exact mul_le_mul_right (h1 w) _
      _ = _ := by rw [lintegral_add_right _ mcW, lintegral_mul_const _ mb, M.bel_one, one_mul]
  have U2 : W ≤ U := lintegral_mono fun w => mul_le_mul_right (by
    have := count_lives BB M (σ := σ) (f := fW) (g := fun _ _ h => ENNReal.ofReal (sure (fun l => √(b : ℝ) • g l) (M.C h)⁻¹)) hY w 0 R 0 0 h fun r hr => by
      rw [zero_add, zero_add, zero_add]
      refine sum_le_sum fun m _ => ?_
      simp only [hfW, eS]; split_ifs <;> simp
    simpa using this) _
  have Uf : U ≠ ⊤ := unknown_ne M hY R h
  have κ0 := RB.hκ
  have VU : V ≤ ENNReal.ofReal (κ + β) * U := by
    refine (lose_split (M := M) (σ := σ) (N := R) RBB hY hσ h).trans ((add_le_add hg le_rfl).trans (le_of_eq ?_))
    rw [← hU, ← add_mul, ← ENNReal.ofReal_add hβ (by linarith), add_comm β]
  -- any other agent
  have F1 : ENNReal.ofReal (S h) ≤ V' := by
    obtain ⟨j, hj⟩ : ∃ j, R * b = j + 1 := ⟨R * b - 1, by have := Nat.mul_pos hR hb; omega⟩
    refine ((ENNReal.ofReal_le_ofReal ?_).trans (lacks_ge (M := M) RB hY h (σ' j h))).trans ?_
    · exact le_add_of_nonneg_left (sub_nonneg.2 (RB.up _ _))
    · rw [hV', hj]; exact lintegral_mono fun w => mul_le_mul_right (by rw [Body.lose]; exact self_le_add_right _ _) _
  have F2 : ∀ s : ℝ, 0 ≤ s → 0 ≤ 2 * s - 8 * s ^ 2 → ENNReal.ofReal (2 * s - 8 * s ^ 2) * W ≤ ENNReal.ofReal (1 + 2 * lam * s ^ 2) * V' + (ENNReal.ofReal (8 * lam * s ^ 2) * V + ENNReal.ofReal (8 * s ^ 2 * (b * S h))) := fun s hs hs1 => by
    have n1 : 0 ≤ 2 * lam * s ^ 2 := by positivity
    have n2 : 0 ≤ 8 * lam * s ^ 2 := by positivity
    have n3 : 0 ≤ 8 * s ^ 2 * (b * S h) := mul_nonneg (by positivity) (mul_nonneg b1.le (S0 h))
    have mL : ∀ m, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal ((b : ℝ) * top p.1 - BB.pay p.1 (σ m p.2)) := loss_meas RBB hσ
    have h1 : ∀ w, ENNReal.ofReal (2 * s - 8 * s ^ 2) * count BB M fW σ R w h ≤ count B M (owes B M top g (2 * lam * s ^ 2) σ') σ' (R * b) w h + (ENNReal.ofReal (8 * lam * s ^ 2) * BB.lose M (fun w => (b : ℝ) * top w) σ R w h + ENNReal.ofReal (8 * s ^ 2 * (b * S h))) := fun w => by
      have h2 := count_lives BB M (σ := σ) (f := fun m w h => ENNReal.ofReal (2 * s - 8 * s ^ 2) * fW m w h) (g := fun m w h => ENNReal.ofReal (8 * lam * s ^ 2) * ENNReal.ofReal ((b : ℝ) * top w - BB.pay w (σ m h))) hY w
        (count B M (owes B M top g (2 * lam * s ^ 2) σ') σ' (R * b) w h + ENNReal.ofReal (8 * s ^ 2 * (b * S h))) R 0 0 h fun r hr => by
          have h3 := tested (M := M) (σ := σ') (N := R * b) (a := fun μ => if μ / b < n then 2 * s * S (r (μ / b)) else 0) (Z := fun μ => (if μ / b < n then s ^ 2 else 0) • fall g (M.C (r (μ / b)))⁻¹)
            RB D hY n1 w
            (fun μ => ⟨fun l => ((M.C (r (μ / b)))⁻¹)⁻¹ *ᵥ g l, (if μ / b < n then s ^ 2 else 0) * (1 / 2), by split_ifs <;> positivity, by rw [fall, smul_smul]⟩)
            (fun μ P hP => by
              split_ifs
              · exact scaled_line hP s
              · simpa using PricedEpisodes.doubt_nonneg (g := g) hP)
            (fun j hj u o => by
              have h0 : ∀ μ, 0 ≤ (((if μ / b < n then s ^ 2 else 0) • fall g (M.C (r (μ / b)))⁻¹) * Δ w u o).trace := fun μ => by
                rw [smul_mul_assoc, trace_smul, smul_eq_mul]
                exact mul_nonneg (by split_ifs <;> positivity) (fall_nn _ (D.psd _ _ _))
              have h1 := sum_le_sum_of_subset_of_nonneg (range_mono hj.le) fun μ _ _ => h0 μ
              rw [sum_blocks (fun _ m => (((if m < n then s ^ 2 else 0) • fall g (M.C (r m))⁻¹) * Δ w u o).trace) b R, hn, sum_range_succ] at h1
              simp only [sum_const, card_range, nsmul_eq_mul, lt_irrefl, ite_false, zero_smul, zero_mul, trace_zero, mul_zero, add_zero] at h1
              have h4 := hp r hr n (by omega) w (fun _ => u) o
              rw [hBB, block_pay] at h4
              simp only [besides, sum_const, card_range, fall_wider b1.le, ← Nat.cast_smul_eq_nsmul ℝ, smul_mul_assoc, mul_smul_comm, trace_smul, smul_eq_mul, ← mul_sum] at h4
              have h5 : ∑ m ∈ range n, (b : ℝ) * (((if m < n then s ^ 2 else 0) • fall g (M.C (r m))⁻¹) * Δ w u o).trace = s ^ 2 * (b * ∑ m ∈ range n, (fall g (M.C (r m))⁻¹ * Δ w u o).trace) := by
                rw [mul_sum, mul_sum]
                refine Finset.sum_congr rfl fun m hm => ?_
                rw [ite_eq_left (mem_range.1 hm), smul_mul_assoc, trace_smul, smul_eq_mul]; ring
              have h6 : (b : ℝ) * ∑ m ∈ range n, (fall g (M.C (r m))⁻¹ * Δ w u o).trace ≤ lam * (top w - B.pay w u) := by
                refine le_of_mul_le_mul_left ?_ b1
                refine le_trans (le_of_eq ?_) (h4.trans (le_of_eq ?_)) <;> ring
              rw [h5] at h1
              have := mul_le_mul_of_nonneg_left h6 (sq_nonneg s)
              linarith) (R * b) le_rfl h
          have h4 := free_floor (s := s) D hF hY hb w hn hr hp
          have l0 : ∀ m, 0 ≤ (b : ℝ) * top w - BB.pay w (σ m (r m)) := fun m => sub_nonneg.2 (RBB.up _ _)
          have e : ∑ m ∈ range R, fW m w (r m) = ∑ m ∈ range n, ENNReal.ofReal ((b : ℝ) * S (r m)) := by
            rw [hn, sum_range_succ, show fW n w (r n) = 0 by simp [hfW], add_zero]
            exact Finset.sum_congr rfl fun m hm => by simp only [hfW]; rw [ite_eq_left (mem_range.1 hm)]
          rw [zero_add, add_zero, ← mul_sum, ← mul_sum, e, ← ENNReal.ofReal_sum_of_nonneg fun m _ => mul_nonneg b1.le (S0 _), ← ENNReal.ofReal_sum_of_nonneg fun m _ => l0 m, ← ENNReal.ofReal_mul hs1, ← ENNReal.ofReal_mul n2, add_assoc, ← ENNReal.ofReal_add n3 (mul_nonneg n2 (sum_nonneg fun m _ => l0 m))]
          refine (ENNReal.ofReal_le_ofReal ?_).trans (ENNReal.ofReal_add_le.trans (add_le_add h3 le_rfl))
          simp only [hS]; linarith
      rw [zero_add, add_zero, count_mul BB M mW hσ, count_mul BB M mL hσ, ← lose_count, add_assoc, add_comm (ENNReal.ofReal (8 * s ^ 2 * (b * S h)))] at h2
      exact h2
    have e3 : ENNReal.ofReal (8 * s ^ 2 * (b * S h)) = ∫⁻ w, M.bel h w * ENNReal.ofReal (8 * s ^ 2 * (b * S h)) := by rw [lintegral_mul_const _ mb, M.bel_one, one_mul]
    refine le_trans ?_ (add_le_add (owes_all RB hY n1 hσ' (R * b) h) le_rfl)
    rw [hW, hV, e3, ← lintegral_const_mul _ mcW, ← lintegral_const_mul _ ml, ← lintegral_add_right _ (mb.mul_const _), ← lintegral_add_right _ (show Measurable fun w => ENNReal.ofReal (8 * lam * s ^ 2) * (M.bel h w * BB.lose M (fun w => (b : ℝ) * top w) σ R w h) + M.bel h w * ENNReal.ofReal (8 * s ^ 2 * (b * S h)) from (ml.const_mul _).add (mb.mul_const _))]
    refine lintegral_mono fun w => ?_
    rw [mul_left_comm, mul_left_comm (ENNReal.ofReal (8 * lam * s ^ 2)), ← mul_add, ← mul_add]
    exact mul_le_mul_right (h1 w) _
  -- in numbers
  have K1 : 1 ≤ κ + β := by linarith
  have z0 : 0 < (κ + β) * (9 * (1 + lam * (κ + β)) + 2 * b) := by positivity
  by_cases hT : V' = ⊤
  · rw [hT, ENNReal.mul_top (by simpa using z0)]; exact le_top
  have Wf : W ≠ ⊤ := ne_top_of_le_ne_top Uf U2
  have Vf : V ≠ ⊤ := ne_top_of_le_ne_top (ENNReal.mul_ne_top (by simp) Uf) VU
  have r1 : V.toReal ≤ (κ + β) * (b * S h + W.toReal) := by
    have := ENNReal.toReal_mono (by finiteness) (VU.trans (mul_le_mul_right U1 _))
    rwa [ENNReal.toReal_mul, ENNReal.toReal_add ENNReal.ofReal_ne_top Wf, ENNReal.toReal_ofReal (mul_nonneg b1.le (S0 h)), ENNReal.toReal_ofReal (by linarith)] at this
  have r2 : S h ≤ V'.toReal := by
    have := ENNReal.toReal_mono hT F1; rwa [ENNReal.toReal_ofReal (S0 h)] at this
  have r3 := free_arith (V := V.toReal) (V' := V'.toReal) (W := W.toReal) (S := S h) ENNReal.toReal_nonneg K1 hl b1.le (fun s hs hs1 => by
    have := ENNReal.toReal_mono (by finiteness) (F2 s hs hs1)
    rw [ENNReal.toReal_mul, ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal hs1, ENNReal.toReal_ofReal (by positivity), ENNReal.toReal_ofReal (by positivity),
      ENNReal.toReal_ofReal (mul_nonneg (by positivity) (mul_nonneg b1.le (S0 h)))] at this
    linarith) r1 r2
  rw [← ENNReal.ofReal_toReal Vf, ← ENNReal.ofReal_toReal hT, ← ENNReal.ofReal_mul z0.le]
  exact ENNReal.ofReal_le_ofReal r3
end Free

/-! ### In blocks of enough episodes what is crossed can be hidden -/

section Class
variable {k α H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [MeasurableSpace H] {L b : ℕ} {Y : ℝ}

/-- `b` is above the number of pairs of keys, or above the number of acts of an episode and one. -/
def Enough (k α : Type*) [Fintype k] [Fintype α] (b : ℕ) : Prop := Fintype.card k * (Fintype.card k + 1) / 2 < b ∨ Fintype.card α + 1 < b

/-- A pattern over `b` episodes that `b` lists of numbers don't see, if they are shorter than `b`. -/
lemma pattern {j : Type*} [Fintype j] [DecidableEq j] (h : Fintype.card j < b) (x : ℕ → j → ℝ) : ∃ c : ℕ → ℝ, ∑ i ∈ range b, c i ^ 2 = 1 ∧ ∀ p, ∑ i ∈ range b, c i * x i p = 0 := by
  obtain ⟨c, c1, c2⟩ := unseen h x
  refine ⟨fun i => if h : i < b then c ⟨i, h⟩ else 0, ?_, fun p => ?_⟩
  · rw [sum_range]; simpa using c1
  · rw [sum_range]; simpa [Finset.sum_apply] using congrFun c2 p

namespace Linear
variable {E : Linear k α Unit}

/-- What a stray `d` tells by itself. -/
noncomputable def alone (E : Linear k α Unit) (Y : ℝ) (L : ℕ) (d : α → ℝ) : Matrix k k ℝ := ∑ l ∈ range L, (Y ^ 2)⁻¹ • vecMulVec (E.Z l () *ᵥ d) (E.Z l () *ᵥ d)

lemma beside_alone (w a o) : E.beside Y L w a o = E.alone Y L (a - E.best L w) := beside_is _ _ _
lemma alone_psd (d : α → ℝ) : (E.alone Y L d).PosSemidef := sum_psd _ _ (by positivity)

/-- **Whatever lists a block lives, there is a pattern over its episodes by which a stray crosses none of them.** -/
theorem hidden (hb : Enough k α b) (u : ℕ → α → ℝ) (d : α → ℝ) : ∃ c : ℕ → ℝ, ∑ i ∈ range b, c i ^ 2 = 1 ∧ ∑ i ∈ range b, c i • E.crossed Y L (u i) d () = 0 := by
  rcases hb with hb | hb
  · set d' := Fintype.card k with hd
    let e := Fintype.equivFin k
    have card : Fintype.card (Σ i : Fin d', Fin (i + 1)) < b := by
      have h1 : Fintype.card (Σ i : Fin d', Fin (i + 1)) = d' * (d' + 1) / 2 := by
        simp only [Fintype.card_sigma, Fintype.card_fin]
        have h2 := Finset.sum_range_id_mul_two (d' + 1)
        rw [Finset.sum_range_succ', add_zero, Nat.add_sub_cancel, Finset.sum_range] at h2
        rw [Nat.mul_comm] at h2
        have h3 : d' * (d' + 1) = 2 * ∑ i : Fin d', ((i : ℕ) + 1) := by rw [h2]; ring
        rw [h3, Nat.mul_div_cancel_left _ zero_lt_two]
      omega
    obtain ⟨c, c1, c2⟩ := pattern card fun i (p : Σ i : Fin d', Fin (i + 1)) => E.crossed Y L (u i) d () (e.symm p.1) (e.symm ⟨p.2, by have := p.1.2; have := p.2.2; omega⟩)
    refine ⟨c, c1, ?_⟩
    have sw : ∀ a p q, E.crossed Y L a d () p q = E.crossed Y L a d () q p := fun a p q => by
      simp only [crossed, Matrix.sum_apply, Matrix.smul_apply, Matrix.add_apply, vecMulVec_apply, smul_eq_mul]
      exact Finset.sum_congr rfl fun l _ => by ring
    have low : ∀ p q : k, (e q : ℕ) ≤ e p → ∑ i ∈ range b, c i * E.crossed Y L (u i) d () p q = 0 := fun p q hpq => by
      have := c2 ⟨e p, ⟨e q, by omega⟩⟩
      simpa using this
    ext p q
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, Matrix.zero_apply]
    rcases le_total (e q : ℕ) (e p) with h | h
    · exact low p q h
    · simp only [sw _ p q]; exact low q p h
  · obtain ⟨c, c1, c2⟩ := pattern (j := Option α) (b := b) (by simpa using hb) fun i p => p.elim 1 (u i)
    refine ⟨c, c1, ?_⟩
    have s0 : ∑ i ∈ range b, c i = 0 := by simpa using c2 none
    have s1 : ∑ i ∈ range b, c i • u i = 0 := by ext p; simpa [Finset.sum_apply] using c2 (some p)
    have key : ∀ l, ∑ i ∈ range b, c i • (E.body L).key l (u i) () = 0 := fun l => by
      have h1 : ∑ i ∈ range b, c i • (E.body L).key l (u i) () = (∑ i ∈ range b, c i) • E.c l () + E.Z l () *ᵥ ∑ i ∈ range b, c i • u i := by
        simp only [body, smul_add, sum_add_distrib, ← sum_smul, mulVec_sum, mulVec_smul]
      rw [h1, s0, s1, zero_smul, mulVec_zero, add_zero]
    ext p q
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, Matrix.zero_apply, crossed, Matrix.add_apply, vecMulVec_apply, mul_sum]
    rw [sum_comm]
    refine Finset.sum_eq_zero fun l _ => ?_
    have kp : ∀ p, ∑ i ∈ range b, c i * (E.body L).key l (u i) () p = 0 := fun p => by simpa [Finset.sum_apply] using congrFun (key l) p
    calc _ = (Y ^ 2)⁻¹ * ((∑ i ∈ range b, c i * (E.body L).key l (u i) () p) * (E.Z l () *ᵥ d) q + (E.Z l () *ᵥ d) p * ∑ i ∈ range b, c i * (E.body L).key l (u i) () q) := by
          rw [Finset.sum_mul, mul_sum, ← sum_add_distrib, mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
      _ = 0 := by rw [kp, kp]; ring

/-- No stray tells more than this for its cost. -/
noncomputable def most (E : Linear k α Unit) (Y : ℝ) (L : ℕ) : ℝ := 2 * ((Y ^ 2)⁻¹ * ∑ l ∈ range L, ∑ i, ∑ j, E.Z l () i j ^ 2) * E.H⁻¹.trace

lemma most_nn : 0 ≤ E.most Y L := mul_nonneg (by positivity) E.pos.inv.posSemidef.trace_nonneg

lemma alone_most (d : α → ℝ) : Under (E.alone Y L d) ((E.most Y L * (1 / 2 * (d ⬝ᵥ E.H *ᵥ d))) • (1 : Matrix k k ℝ)) := fun y => by
  rw [one_form, alone, form_sum]
  have dd : d ⬝ᵥ d ≤ E.H⁻¹.trace * (d ⬝ᵥ E.H *ᵥ d) := by
    rcases isEmpty_or_nonempty α with he | he
    · simp [dotProduct]
    · have t0 := E.pos.inv.trace_pos
      have := least_known E.pos.inv t0 d
      rw [Matrix.nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 E.pos.isUnit), one_div, inv_mul_le_iff₀ t0] at this
      exact this
  have h1 : ∀ l, ((E.Z l () *ᵥ d) ⬝ᵥ y) ^ 2 ≤ (∑ i, ∑ j, E.Z l () i j ^ 2) * (d ⬝ᵥ d) * (y ⬝ᵥ y) := fun l => by
    have h2 : ((E.Z l () *ᵥ d) ⬝ᵥ y) ^ 2 ≤ ((E.Z l () *ᵥ d) ⬝ᵥ (E.Z l () *ᵥ d)) * (y ⬝ᵥ y) := by simpa only [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ (E.Z l () *ᵥ d) y
    refine h2.trans (mul_le_mul_of_nonneg_right ?_ (self_nonneg' y))
    rw [Finset.sum_mul]
    simp only [dotProduct, mulVec, ← sq]
    exact sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq univ _ _
  have h2 := mul_le_mul_of_nonneg_left (sum_le_sum fun l (_ : l ∈ range L) => h1 l) (by positivity : 0 ≤ (Y ^ 2)⁻¹)
  rw [← Finset.sum_mul, ← Finset.sum_mul] at h2
  refine h2.trans ?_
  have h3 := mul_le_mul_of_nonneg_left dd (mul_nonneg (by positivity) (self_nonneg' y) : 0 ≤ (Y ^ 2)⁻¹ * (∑ l ∈ range L, ∑ i, ∑ j, E.Z l () i j ^ 2) * (y ⬝ᵥ y))
  rw [most]
  refine le_trans (le_of_eq (by ring)) (h3.trans (le_of_eq (by ring)))

/-- **Every linear-quadratic body, in blocks of enough episodes, is in the class of `ByDone`, with `c = 1`.** The parts: what each episode of the block does beside the best list. On top of ANY lists each can be done over the block by a pattern that hides what is crossed; its sign is taken so that it costs no more. -/
theorem blocks_ask (hb : Enough k α b) : Asks (block (E.body L) b) Y (fun w => b * E.peak L w) (besides (E.beside Y L) b) () 1 (E.most Y L) where
  hc := zero_le_one
  hβ := most_nn
  one _ := rfl
  best m := ⟨fun _ => E.best L m, by rw [block_pay]; simp [peak]⟩
  parts w u := by
    refine ⟨b, fun i => 1 / 2 * ((u i - E.best L w) ⬝ᵥ E.H *ᵥ (u i - E.best L w)), fun i => E.alone Y L (u i - E.best L w), fun i _ => ⟨mul_nonneg (by norm_num) (form_nonneg E.pos _), alone_psd _, alone_most _, fun m u₀ t ht => ?_⟩, ?_, fun y => ?_⟩
    · set d := u i - E.best L w with hd
      obtain ⟨c, c1, c2⟩ := hidden (E := E) (Y := Y) (L := L) hb u₀ d
      set A := ∑ j ∈ range b, c j * ((u₀ j - E.best L m) ⬝ᵥ E.H *ᵥ d) with hA
      obtain ⟨ε, e1, e2⟩ : ∃ ε : ℝ, ε ^ 2 = 1 ∧ ε * A ≤ 0 := by
        rcases le_total A 0 with h | h
        · exact ⟨1, by norm_num, by linarith⟩
        · exact ⟨-1, by norm_num, by linarith⟩
      have st := Real.sq_sqrt ht.le
      have cost : ∀ v : ℕ → α → ℝ, (b : ℝ) * E.peak L m - (block (E.body L) b).pay m v = ∑ j ∈ range b, 1 / 2 * ((v j - E.best L m) ⬝ᵥ E.H *ᵥ (v j - E.best L m)) := fun v => by
        rw [block_pay]; simp only [← loses_square, sum_sub_distrib]; simp
      refine ⟨fun j => u₀ j + (ε * √t * c j) • d, ?_, fun y => le_of_eq ?_⟩
      · rw [cost, cost]
        have e : ∑ j ∈ range b, 1 / 2 * ((u₀ j + (ε * √t * c j) • d - E.best L m) ⬝ᵥ E.H *ᵥ (u₀ j + (ε * √t * c j) • d - E.best L m)) =
            ∑ j ∈ range b, 1 / 2 * ((u₀ j - E.best L m) ⬝ᵥ E.H *ᵥ (u₀ j - E.best L m)) + √t * (ε * A) + ε ^ 2 * √t ^ 2 * (∑ j ∈ range b, c j ^ 2) * (1 / 2 * (d ⬝ᵥ E.H *ᵥ d)) := by
          rw [hA, mul_sum, mul_sum, mul_sum, Finset.sum_mul, ← sum_add_distrib, ← sum_add_distrib]
          refine Finset.sum_congr rfl fun j _ => ?_
          have h1 : u₀ j + (ε * √t * c j) • d - E.best L m = (u₀ j - E.best L m) + (ε * √t * c j) • d := by abel
          rw [h1]
          simp only [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, form_swap E.pos.1 d (u₀ j - E.best L m)]; ring
        rw [e, e1, st, c1]
        have := mul_nonpos_of_nonneg_of_nonpos (Real.sqrt_nonneg t) e2
        linarith
      · rw [block_told, block_told]
        have e : ∑ j ∈ range b, (E.body L).told Y L (u₀ j + (ε * √t * c j) • d) () = ∑ j ∈ range b, (E.body L).told Y L (u₀ j) () + (ε * √t) • ∑ j ∈ range b, c j • E.crossed Y L (u₀ j) d () + (ε ^ 2 * √t ^ 2 * ∑ j ∈ range b, c j ^ 2) • E.alone Y L d := by
          rw [smul_sum, mul_sum, sum_smul, ← sum_add_distrib, ← sum_add_distrib]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [told_stray, smul_smul, alone]; congr 2; ring
        rw [e, c2, e1, st, c1, smul_zero, add_zero, one_mul, mul_one]
    · rw [one_mul, block_pay, show (b : ℝ) * E.peak L w = ∑ _i ∈ range b, E.peak L w by simp, ← sum_sub_distrib]
      simp only [loses_square]; exact le_rfl
    · simp only [besides, beside_alone]; exact le_rfl

lemma inv_cont {X : Type*} [TopologicalSpace X] {f : X → Matrix k k ℝ} (hf : Continuous f) (hp : ∀ x, (f x).PosDef) : Continuous fun x => (f x)⁻¹ := by
  simp only [Matrix.inv_def, Ring.inverse_eq_inv']
  exact (hf.matrix_det.inv₀ fun x => (hp x).det_pos.ne').smul hf.matrix_adjugate

lemma blocks_near (M : Mind k H Y) (m : ℕ) (h : H) : Continuous fun u => count_done (block (E.body L) b) M (fun w => b * E.peak L w) (fun l => √(b : ℝ) • E.bend L l) () m h u := by
  have ck : ∀ l i, Continuous fun u : ℕ → α → ℝ => (E.body L).key l (u i) () := fun l i => continuous_const.add (Continuous.matrix_mulVec continuous_const (continuous_apply i))
  have c2 : Continuous fun u : ℕ → α → ℝ => then_known (block (E.body L) b) M () h u := by
    refine continuous_const.add (Continuous.congr ?_ fun u => (block_told (B := E.body L) (Y := Y) u).symm)
    simp only [Body.told]
    refine continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun l _ => continuous_matrix fun p q => ?_
    simp only [Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
    exact continuous_const.mul (((continuous_apply p).comp (ck l i)).mul ((continuous_apply q).comp (ck l i)))
  have c3 := inv_cont c2 fun u => known_pos h u
  have c4 : Continuous fun u : ℕ → α → ℝ => (block (E.body L) b).pay (M.mean h) u := by
    simp only [block_pay, pay_is]
    refine continuous_finsetSum _ fun i _ => ?_
    have ci : Continuous fun u : ℕ → α → ℝ => u i := continuous_apply i
    exact (continuous_const.add (continuous_const.dotProduct ci)).sub (continuous_const.mul (ci.dotProduct (continuous_const.matrix_mulVec ci)))
  refine (continuous_const.sub c4).add (continuous_const.mul (continuous_const.mul (continuous_finsetSum _ fun l _ => ?_)))
  exact continuous_const.dotProduct (c3.matrix_mulVec continuous_const)

/-- Where the best pay doesn't bend, the best list is one and the same. -/
lemma best_same (h0 : ∀ l, E.bend L l = 0) (v m : k → ℝ) : E.best L v = E.best L m := by
  have h1 := bend_sq (E := E) (L := L) (v - m)
  simp only [h0, zero_dotProduct, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero] at h1
  have h2 : (E.slope L)ᵀ *ᵥ (v - m) = 0 := by
    by_contra hne
    have := E.pos.inv.dotProduct_mulVec_pos hne
    rw [star_trivial, ← h1] at this; exact lt_irrefl _ this
  have h3 : E.best L v - E.best L m = E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ (v - m)) := by rw [best, best, ← mulVec_sub, mulVec_sub (E.slope L)ᵀ]; congr 1; abel
  rw [h2, mulVec_zero, sub_eq_zero] at h3; exact h3

/-- **Every body whose episodes are linear and quadratic, moves known and sure.** There is one agent, not told how long it lives, that sets `b` episodes at once and is, for every number `R` of blocks, from every belief and mean, within `351 + 324 log R + 6 b` of ANY agent, one that sets each of the `R b` episodes by all it has met. -/
theorem near_any (E : Linear k α Unit) (L : ℕ) (M : Mind k H Y) (hY : 0 < Y) (hb : Enough k α b) :
    ∃ act : ℕ → H → ℕ → α → ℝ, (∀ m, Measurable (act m)) ∧ ∀ R, 0 < R → ∀ σ' : ℕ → H → α → ℝ, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * (block (E.body L) b).lose M (fun w => b * E.peak L w) (run act R) R w h ≤
        ENNReal.ofReal (351 + 324 * Real.log R + 6 * b) * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ' (R * b) w h := by
  have b0 : 0 < b := by rcases hb with h | h <;> omega
  by_cases h0 : ∀ l, E.bend L l = 0
  · refine ⟨fun _ _ _ => E.best L 0, fun _ => measurable_const, fun R _ σ' _ h => ?_⟩
    have : ∀ w, (block (E.body L) b).lose M (fun w => b * E.peak L w) (run (fun _ _ _ => E.best L 0) R) R w h = 0 := fun w => by
      rw [lose_count]
      refine count_none _ M hY R (fun m _ w h => ?_) w h
      rw [run, block_pay, best_same h0 0 w]; simp [peak]
    simp [this]
  · obtain ⟨l, hl⟩ := not_forall.1 h0
    have RB : Bends (E.body L) (E.peak L) (E.bend L) 1 := bends
    have RBB := block_bends (b := b) RB
    have D : Beside (E.body L) Y (fun w => (E.body L).told Y L (E.best L w) ()) (E.beside Y L) := beside_sure () fun _ => rfl
    have A : Asks (block (E.body L) b) Y (fun w => b * E.peak L w) (besides (E.beside Y L) b) () 1 (E.most Y L) := blocks_ask hb
    obtain ⟨η, act, h1, h2, h3⟩ := there_is (o₀ := ()) M RBB most_nn (β := E.most Y L) (l := l) (smul_ne_zero (Real.sqrt_pos.2 (by exact_mod_cast b0)).ne' hl) (TopologicalSpace.denseSeq (ℕ → α → ℝ)) fun m h u ε hε => by
      obtain ⟨i, hi⟩ := (TopologicalSpace.denseRange_denseSeq (ℕ → α → ℝ)).exists_mem_open ((isOpen_Iio (a := count_done (block (E.body L) b) M (fun w => b * E.peak L w) (fun l => √(b : ℝ) • E.bend L l) () m h u + ε)).preimage (blocks_near (E := E) (L := L) (b := b) M m h)) ⟨u, by simpa using hε⟩
      exact ⟨i, le_of_lt hi⟩
    refine ⟨act, h2, fun R hR σ' hσ' h => ?_⟩
    have l0 := Real.log_natCast_nonneg R
    refine (free_rivals RB D (fun w => told_psd _ _ _ _) hY b0 hR (by positivity) zero_le_two (fun n => h2 _) hσ' (done_paid RBB A hY h1 h3 R h) (done_gives RBB A hY h1 h2 h3 R h)).trans (le_of_eq ?_)
    congr 2; ring
end Linear
end Class

/-! ### Moves -/

section Moves
variable {k x i H : Type*} [Fintype k] [DecidableEq k] [Fintype x] [DecidableEq x] [Fintype i] [DecidableEq i] [MeasurableSpace H] {S b : ℕ} {Y : ℝ}

/-- **An episode of linear moves and square costs**: `x (s + 1) = A x + B a + e` from `x₀`, paid at each place by `C x · v`, less `x·Q x / 2` and `a·R a / 2`. Nothing is asked of `A`, `B`, `C`; `Q ≥ 0`, `R > 0`. -/
structure Moves (k x i : Type*) [Fintype k] [Fintype x] [Fintype i] where
  A : ℕ → Matrix x x ℝ
  B : ℕ → Matrix x i ℝ
  e : ℕ → x → ℝ
  x₀ : x → ℝ
  C : ℕ → Matrix k x ℝ
  Q : ℕ → Matrix x x ℝ
  R : ℕ → Matrix i i ℝ
  hQ : ∀ s, (Q s).PosSemidef
  hR : ∀ s, (R s).PosDef

namespace Moves
variable (T : Moves k x i)

/-- The place after `s` acts of the list `a`. -/
def place (a : Fin S × i → ℝ) : ℕ → x → ℝ
  | 0 => T.x₀
  | s + 1 => T.A s *ᵥ place a s + T.B s *ᵥ (fun j => if h : s < S then a (⟨s, h⟩, j) else 0) + T.e s

/-- What an episode costs. -/
noncomputable def cost (S : ℕ) (a : Fin S × i → ℝ) : ℝ :=
  1 / 2 * ∑ s ∈ range (S + 1), T.place a s ⬝ᵥ T.Q s *ᵥ T.place a s + 1 / 2 * ∑ s : Fin S, (fun j => a (s, j)) ⬝ᵥ T.R s *ᵥ (fun j => a (s, j))

/-- The place with no act, and how the acts sway it. -/
def drift : ℕ → x → ℝ
  | 0 => T.x₀
  | s + 1 => T.A s *ᵥ drift s + T.e s
def pick (S s : ℕ) : Matrix i (Fin S × i) ℝ := fun j p => if (p.1 : ℕ) = s ∧ p.2 = j then 1 else 0
def swayed (S : ℕ) : ℕ → Matrix x (Fin S × i) ℝ
  | 0 => 0
  | s + 1 => T.A s * swayed S s + T.B s * pick S s

lemma pick_is (a : Fin S × i → ℝ) (s : ℕ) : pick S s *ᵥ a = fun j => if h : s < S then a (⟨s, h⟩, j) else 0 := by
  ext j
  simp only [mulVec, dotProduct, pick, ite_mul, one_mul, zero_mul]
  split_ifs with h
  · rw [Finset.sum_eq_single (⟨⟨s, h⟩, j⟩ : Fin S × i)]
    · simp
    · rintro ⟨p, q⟩ _ hne
      refine ite_eq_right fun ⟨h1, h2⟩ => hne ?_
      simp only at h1 h2; subst h1; subst h2; rfl
    · simp
  · exact Finset.sum_eq_zero fun p _ => ite_eq_right fun ⟨h1, _⟩ => h (h1 ▸ p.1.2)

/-- **Where an episode is hangs linearly on the list of its acts.** -/
lemma place_is (a : Fin S × i → ℝ) (s : ℕ) : T.place a s = T.drift s + T.swayed S s *ᵥ a := by
  induction s with
  | zero => simp [place, drift, swayed]
  | succ s ih => rw [place, ih, drift, swayed, ← pick_is, mulVec_add, add_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]; abel

noncomputable def bent (S : ℕ) : Matrix (Fin S × i) (Fin S × i) ℝ :=
  ∑ s ∈ range (S + 1), (T.swayed S s)ᵀ * T.Q s * T.swayed S s + ∑ s : Fin S, (pick S s)ᵀ * T.R s * pick S s

lemma carried {m n : Type*} [Fintype m] [Fintype n] (K : Matrix m n ℝ) (G : Matrix m m ℝ) (a : n → ℝ) : a ⬝ᵥ (Kᵀ * G * K) *ᵥ a = (K *ᵥ a) ⬝ᵥ G *ᵥ (K *ᵥ a) := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]

lemma bent_form (a : Fin S × i → ℝ) : a ⬝ᵥ T.bent S *ᵥ a = ∑ s ∈ range (S + 1), (T.swayed S s *ᵥ a) ⬝ᵥ T.Q s *ᵥ (T.swayed S s *ᵥ a) + ∑ s : Fin S, (fun j => a (s, j)) ⬝ᵥ T.R s *ᵥ (fun j => a (s, j)) := by
  simp only [bent, add_mulVec, sum_mulVec, dotProduct_add, dotProduct_sum, carried]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  have : pick S s *ᵥ a = fun j => a (s, j) := by rw [pick_is]; simp
  rw [this]

lemma bent_pos : (T.bent S).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun a ha => ?_
  · refine Matrix.IsHermitian.add ?_ ?_
    · refine (posSemidef_sum _ fun s _ => ?_).1
      have := (T.hQ s).conjTranspose_mul_mul_same (T.swayed S s); rwa [conjTranspose_eq_transpose_of_trivial] at this
    · refine (posSemidef_sum _ fun s _ => ?_).1
      have := (T.hR s).posSemidef.conjTranspose_mul_mul_same (pick S s); rwa [conjTranspose_eq_transpose_of_trivial] at this
  · rw [star_trivial, bent_form]
    refine add_pos_of_nonneg_of_pos (sum_nonneg fun s _ => psd_form (T.hQ s) _) ?_
    obtain ⟨⟨s, j⟩, h⟩ := Function.ne_iff.1 ha
    refine sum_pos' (fun s _ => psd_form (T.hR s).posSemidef _) ⟨s, mem_univ _, ?_⟩
    have := (T.hR s).dotProduct_mulVec_pos (x := fun j => a (s, j)) fun h0 => h (congrFun h0 j)
    rwa [star_trivial] at this

/-- The episode as one that is linear in the list of its acts. -/
noncomputable def list (S : ℕ) : Linear k (Fin S × i) Unit where
  p _ := 1
  nn _ := zero_le_one
  one := by simp
  c l _ := T.C l *ᵥ T.drift l
  Z l _ := T.C l * T.swayed S l
  H := T.bent S
  pos := T.bent_pos
  q := ∑ s ∈ range (S + 1), (T.swayed S s)ᵀ *ᵥ (T.Q s *ᵥ T.drift s)
  f := 1 / 2 * ∑ s ∈ range (S + 1), T.drift s ⬝ᵥ T.Q s *ᵥ T.drift s

/-- It is the same episode: the same places are paid. -/
theorem list_key (l : ℕ) (a : Fin S × i → ℝ) : ((T.list S).body (S + 1)).key l a () = T.C l *ᵥ T.place a l := by
  simp only [Linear.body, list]; rw [place_is, mulVec_add, mulVec_mulVec]

/-- And it costs the same. -/
theorem list_fare (a : Fin S × i → ℝ) : ((T.list S).body (S + 1)).fare a = T.cost S a := by
  simp only [Linear.body, list, cost, bent_form, place_is, sum_dotProduct]
  have h1 : ∑ s ∈ range (S + 1), (T.drift s + T.swayed S s *ᵥ a) ⬝ᵥ T.Q s *ᵥ (T.drift s + T.swayed S s *ᵥ a) = ∑ s ∈ range (S + 1), T.drift s ⬝ᵥ T.Q s *ᵥ T.drift s +
      2 * ∑ s ∈ range (S + 1), ((T.swayed S s)ᵀ *ᵥ (T.Q s *ᵥ T.drift s)) ⬝ᵥ a + ∑ s ∈ range (S + 1), (T.swayed S s *ᵥ a) ⬝ᵥ T.Q s *ᵥ (T.swayed S s *ᵥ a) := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    have e : ((T.swayed S s)ᵀ *ᵥ (T.Q s *ᵥ T.drift s)) ⬝ᵥ a = (T.swayed S s *ᵥ a) ⬝ᵥ T.Q s *ᵥ T.drift s := by
      rw [mulVec_transpose, ← dotProduct_mulVec, dotProduct_comm]
    rw [e]
    simp only [mulVec_add, dotProduct_add, add_dotProduct, form_swap (T.hQ s).1 (T.drift s) (T.swayed S s *ᵥ a)]; ring
  rw [h1]; ring

/-- **The closed statement for linear moves**: `Linear.near_any` for the episode of `S` acts. It is enough that `b` is above half `d (d + 1)`, `d` the number of keys, however long the episode and however many the acts and places. -/
theorem near_any (T : Moves k x i) (S : ℕ) (M : Mind k H Y) (hY : 0 < Y) (hb : Enough k (Fin S × i) b) :
    ∃ act : ℕ → H → ℕ → Fin S × i → ℝ, (∀ m, Measurable (act m)) ∧ ∀ R, 0 < R → ∀ σ' : ℕ → H → Fin S × i → ℝ, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * (block ((T.list S).body (S + 1)) b).lose M (fun w => b * (T.list S).peak (S + 1) w) (run act R) R w h ≤
        ENNReal.ofReal (351 + 324 * Real.log R + 6 * b) * ∫⁻ w, M.bel h w * ((T.list S).body (S + 1)).lose M ((T.list S).peak (S + 1)) σ' (R * b) w h :=
  (T.list S).near_any (S + 1) M hY hb
end Moves

/-- **Place and speed**: an act adds to the speed, the speed to the place, and the place is paid. `B` has no inverse, and an act reaches what is paid only a move later. -/
noncomputable def placeSpeed (ρ : ℝ) (hρ : 0 < ρ) : Moves k (k ⊕ k) k where
  A _ := fromBlocks 1 1 0 1
  B _ := fromRows 0 1
  e _ := 0
  x₀ := 0
  C _ := fromCols 1 0
  Q _ := 0
  R _ := ρ • 1
  hQ _ := .zero
  hR _ := Matrix.PosDef.one.smul hρ

lemma late_act (ρ : ℝ) (hρ : 0 < ρ) (s) : (placeSpeed (k := k) ρ hρ).C (s + 1) * (placeSpeed (k := k) ρ hρ).B s = 0 := by
  simp [placeSpeed, fromCols_mul_fromRows]
end Moves

/-! ### One act, one episode at a time -/

section Lone
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ p : ℝ}

/-- One act, its place is what it sets: paid `a · v`, less `ρ |a|² / 2`. -/
noncomputable def oneAct (k : Type*) [Fintype k] [DecidableEq k] (ρ : ℝ) (hρ : 0 < ρ) : Linear k k Unit where
  p _ := 1
  nn _ := zero_le_one
  one := by simp
  c _ _ := 0
  Z _ _ := 1
  H := ρ • 1
  pos := Matrix.PosDef.one.smul hρ
  q := 0
  f := 0

lemma doubt_trace {ι : Type*} [Fintype ι] (g : ι → k → ℝ) (P : Matrix k k ℝ) : sure g P = 1 / 2 * ((∑ l, vecMulVec (g l) (g l)) * P⁻¹).trace := by
  rw [PricedEpisodes.doubt, Finset.sum_mul, trace_sum]; simp only [trace_form]

/-- After one act what isn't known hangs on its size alone. -/
lemma size_alone (hp : 0 < p) (hY : 0 < Y) (a : k → ℝ) : ((p • (1 : Matrix k k ℝ) + (Y ^ 2)⁻¹ • vecMulVec a a)⁻¹).trace = p⁻¹ * (Fintype.card k - (Y ^ 2)⁻¹ * (a ⬝ᵥ a) / (p + (Y ^ 2)⁻¹ * (a ⬝ᵥ a))) := by
  set c := (Y ^ 2)⁻¹ with hc
  have c0 : 0 < c := by positivity
  have q0 : 0 < p + c * (a ⬝ᵥ a) := by have := mul_nonneg c0.le (self_nonneg' a); linarith
  have h1 : (p • (1 : Matrix k k ℝ) + c • vecMulVec a a)⁻¹ = p⁻¹ • ((1 : Matrix k k ℝ) - (c / (p + c * (a ⬝ᵥ a))) • vecMulVec a a) := by
    refine Matrix.inv_eq_right_inv ?_
    have h2 : vecMulVec a a * vecMulVec a a = (a ⬝ᵥ a) • vecMulVec a a := by rw [vecMulVec_mul_vecMulVec, vecMulVec_smul]
    simp only [mul_smul_comm, add_mul, mul_sub, smul_mul_assoc, one_mul, mul_one, h2, smul_smul, smul_add, smul_sub]
    have e1 : p⁻¹ * p = 1 := by field_simp
    have e2 : p⁻¹ * c = p⁻¹ * (p * (c / (p + c * (a ⬝ᵥ a)))) + p⁻¹ * (c * (c / (p + c * (a ⬝ᵥ a)) * (a ⬝ᵥ a))) := by field_simp
    rw [e1, one_smul]
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    linear_combination (vecMulVec a a i j) * e2
  rw [h1, trace_smul, trace_sub, trace_one, trace_smul, trace_vecMulVec, smul_eq_mul, smul_eq_mul]; ring

/-- **Where every direction is as little known as the next, the best single act doesn't ask across the mean.** By the price of `ByDone`, at any count of episodes done, any act is beaten by the one of the same size along the mean, unless it is that one. This is for such a belief alone; after one act along the mean it is no longer such. -/
theorem lone_way (hρ : 0 < ρ) (hp : 0 < p) (hY : 0 < Y) (M : Mind k H Y) (h : H) (hC : (M.C h)⁻¹ = p • 1) (hm : M.mean h ≠ 0) (n : ℕ) (a : k → ℝ) (ha : a ≠ (√(a ⬝ᵥ a) / √(M.mean h ⬝ᵥ M.mean h)) • M.mean h) :
    let E := oneAct k ρ hρ
    count_done (E.body 1) M (E.peak 1) (E.bend 1) () n h ((√(a ⬝ᵥ a) / √(M.mean h ⬝ᵥ M.mean h)) • M.mean h) < count_done (E.body 1) M (E.peak 1) (E.bend 1) () n h a := by
  intro E
  set m := M.mean h with hmd
  set v := (√(a ⬝ᵥ a) / √(m ⬝ᵥ m)) • m with hv
  have a0 := self_nonneg' a
  have m0 : 0 < m ⬝ᵥ m := (self_nonneg' m).lt_of_ne fun h => hm (dotProduct_self_eq_zero.1 h.symm)
  have r0 := Real.sqrt_pos.2 m0
  have sa := Real.sq_sqrt a0
  have sm := Real.sq_sqrt m0.le
  have vm : m ⬝ᵥ v = √(a ⬝ᵥ a) * √(m ⬝ᵥ m) := by
    rw [hv, dotProduct_smul, smul_eq_mul, div_mul_eq_mul_div, div_eq_iff r0.ne', mul_assoc, ← sq, sm]
  have vv : v ⬝ᵥ v = a ⬝ᵥ a := by
    rw [hv, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, div_pow, sa, sm]; field_simp
  have known : ∀ u, then_known (E.body 1) M () h u = p • 1 + (Y ^ 2)⁻¹ • vecMulVec u u := fun u => by
    rw [then_known, hC]; simp [Body.told, Linear.body, E, oneAct]
  have same : sure (E.bend 1) (then_known (E.body 1) M () h v) = sure (E.bend 1) (then_known (E.body 1) M () h a) := by
    have D : ∑ l, vecMulVec (E.bend 1 l) (E.bend 1 l) = ρ⁻¹ • (1 : Matrix k k ℝ) := by
      rw [Linear.bend_is]
      have : (ρ • (1 : Matrix k k ℝ))⁻¹ = ρ⁻¹ • 1 := Matrix.inv_eq_right_inv (by simp [smul_smul, hρ.ne'])
      simp [Linear.slope, E, oneAct, this]
    rw [doubt_trace, doubt_trace, D, known, known]
    simp only [smul_mul_assoc, one_mul, trace_smul, size_alone hp hY, vv]
  have pay : ∀ u, (E.body 1).pay m u = m ⬝ᵥ u - ρ / 2 * (u ⬝ᵥ u) := fun u => by
    rw [Linear.pay_is]; simp [Linear.slope, Linear.rest, E, oneAct, smul_mulVec]; ring
  have cross : m ⬝ᵥ a < m ⬝ᵥ v := by
    have h1 : 0 < (a - v) ⬝ᵥ (a - v) := (self_nonneg' _).lt_of_ne fun h => ha (sub_eq_zero.1 (dotProduct_self_eq_zero.1 h.symm))
    simp only [sub_dotProduct, dotProduct_sub, vv] at h1
    have h2 : a ⬝ᵥ v = √(a ⬝ᵥ a) / √(m ⬝ᵥ m) * (m ⬝ᵥ a) := by rw [hv, dotProduct_smul, smul_eq_mul, dotProduct_comm a m]
    rw [dotProduct_comm v a, h2] at h1
    have h3 : √(a ⬝ᵥ a) / √(m ⬝ᵥ m) * (m ⬝ᵥ a) < √(a ⬝ᵥ a) ^ 2 := by rw [sa]; linarith
    have q0 : 0 < √(a ⬝ᵥ a) := (Real.sqrt_nonneg _).lt_of_ne fun h => by rw [← h] at h3; simp at h3
    rw [vm]
    rw [div_mul_eq_mul_div, div_lt_iff₀ r0] at h3
    refine lt_of_mul_lt_mul_left (a := √(a ⬝ᵥ a)) ?_ q0.le
    nlinarith
  rw [count_done, count_done, same, pay, pay, vv]; linarith
end Lone

/-! ### Kicks -/

/-- One key, one act, and a place that starts at `1` and is kicked by `1` to either side. -/
noncomputable def kicked : Linear Unit Unit Bool where
  p _ := 1 / 2
  nn _ := by norm_num
  one := by simp
  c _ o _ := if o then 2 else 0
  Z _ _ := 1
  H := 1
  pos := Matrix.PosDef.one
  q := 0
  f := 0

/-- **What breaks with kicks**: what the best place tells hangs on the kicks, and no one `F` stands for it in all courses. -/
theorem kicks_break {Y : ℝ} (hY : 0 < Y) : ¬ ∃ F, Beside (kicked.body 1) Y F (kicked.beside Y 1) := by
  rintro ⟨F, D⟩
  have b0 : kicked.best 1 0 = 0 := by simp [Linear.best, kicked]
  have h1 := D.less 0 (kicked.best 1 0) false 1
  have h2 := D.more 0 (kicked.best 1 0) true 1
  have z : ∀ o, kicked.beside Y 1 0 (kicked.best 1 0) o = 0 := fun o => by rw [Linear.beside_is]; simp
  have t : ∀ o, (kicked.body 1).told Y 1 (kicked.best 1 0) o = (Y ^ 2)⁻¹ • vecMulVec (fun _ => if o then 2 else 0) (fun _ => if o then 2 else 0) := fun o => by
    rw [b0]; simp [Body.told, Linear.body, kicked]
  rw [z, t] at h1 h2
  simp [dotProduct, mulVec, vecMulVec_apply] at h1 h2
  have : 0 < (Y ^ 2)⁻¹ * (2 * 2) := by positivity
  linarith

end LinearEpisodes
end Bamdp

#print axioms Bamdp.LinearEpisodes.Linear.bends
#print axioms Bamdp.LinearEpisodes.Linear.both_sides
#print axioms Bamdp.LinearEpisodes.free_rivals
#print axioms Bamdp.LinearEpisodes.Linear.blocks_ask
#print axioms Bamdp.LinearEpisodes.Linear.near_any
#print axioms Bamdp.LinearEpisodes.Moves.list_fare
#print axioms Bamdp.LinearEpisodes.Moves.near_any
#print axioms Bamdp.LinearEpisodes.lone_way
#print axioms Bamdp.LinearEpisodes.kicks_break
