import BamdpLadder
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Topology.Order.IntermediateValue

/-!
# How far critic plus doubt is from the Bayes-optimal agent

Not from one that is told the world. The moves are known, there is no chance, and an act pays `base + φ · w` with `w` unknown (`Ground`). An agent sees its record and nothing else, and is the same function for every `w`. A bound from below for every agent holds for the Bayes-optimal one, so a bound from above over it is a factor against Bayes. No claim of being told is used, and `Account.Raised` isn't: it looks ahead over the true record.

**What every agent loses** (`least`, any moves). Turn the signs of the weights no act has spent yet; the record so far stays as it is. If at each act the mean price over those signs is at least `u i` for each weight the act spends, then every agent loses `u i` for each weight that every way spends. An act spends at least what its key speaks of. It may be made to spend more, for instance what it passes by.
* So what sets the cases apart is **what an act costs in the mean over the weights it speaks of for the first time**. `γ` is the least of it over all acts, the cheapest teller among them.

**Near Bayes.** Roads: no act changes where one gets, so critic plus doubt with the memory held still is the act with the largest claim (`Greedy`).
* `rule_most`: keys of one weight each, `|w i| ≤ S i`: the rule loses at most `2 b S i` for each weight met, `b` the largest key.
* `forks_near`: two acts a place, about one weight, signs `± S i`: at most `2 b / γ` times the loss of any agent. It hangs on neither the number of weights nor the length. `1 - 2γ` is the part of the unknown gap between two acts that what is known may make up for. The doubt is that of the box, a sum over weights, and no `√d` comes in.
* `law_near`: if what is known doesn't set the acts of a fork apart, `4 b` for every even prior (`Even`: signs, a box, independent Gaussians by `even_gaussian`). There any doubt above 0 does, and it needn't be a bound (`even_most`).
* `door_all`: a door for good. Every agent is `n |w|` behind who is told, so all are Bayes-optimal for signs and a bound against being told says nothing.

**Not near Bayes** (`not_near`). `d` forks, and before them a question at price `lam` with all weights in its answer, each at a scale of its own. For each `K` there are such worlds where the rule loses over `K` times what another agent on the record does.
* `rule_passes`: the rule asks only if the answer's own pay might make up for the price. That the answer is of use later is in no claim, as the memory is held still.
* `ask_least`: who doesn't ask loses all of `Σ |w i|` in the mean, and any agent the less of that and `lam`. `asker_most`: who asks and reads the answer digit by digit loses `lam` and as little more as one likes, for EVERY `w`. So no prior saves the rule, a Gaussian one neither. Without chance one number tells any number of weights, and dimensions are no currency.
* So here the factor is `Σ |w i| / lam`, that is `1 / γ`, from both sides.

**The doubt that makes the factor least** (`arm`: one unknown pay `w`, an act that pays `b`, `n + 1` times, any prior on finitely many values).
* `arm_least`: every agent loses the less of one try, `E (b - w)⁺`, and all misses, `(n + 1) E (w - b)⁺`.
* `fits_one`, `fitted_best`, `fitted_only`: there is one `q`, hanging on prior and length and not on `b`, at which the two are equal. The rule that claims `q` is Bayes-optimal for every `b`. Any other claim loses strictly more for each `b` between.
* `box_far`: the box doubt has no factor. If `w = S` with weight `p`, else `-S`, it loses `(1 - p) S` where never trying loses `(n + 1) p S`.
* So the doubt is a price, not a bound on the error: as large as pays back over the acts to come. For a Gaussian it is about `σ √(2 log n)` (by hand).

What it does not say.
* Much of the rule in `forks_near` and `law_near`. On forks that don't come back any agent at all is within `4 b / γ` of any other (`UntilWrongBayes.anyone`), and under `law_near`'s conditions the rule is Bayes-optimal, factor 1 (`law_exact`). `γ` counts what an act passes by, not only what it speaks of: silence can be the cheap act (`silence`).
* That `not_near` needs digits: one weight and one sign will do (`one_bit`). It is for priors even in the signs.
* **"Just if" is false** (by hand). A small `γ` need not hurt: a cheap teller may tell what is of no use later, or what no one can read out, like the sum of many signs. `γ` bounded is enough where the rule's own loss is bounded, and it is needed in the family `ask`. What would be exact is the price of an act against what its answer saves LATER, and that is the Bayes-optimal agent's own sum again.
* Nothing for the rule where acts change where one gets, only for the bound from below. There the rule's own loss has to come from elsewhere (`BamdpHeldPlan`), and is divided by `least`.
* Nothing for keys that speak of several weights at once, on the side of the rule. The bound from below allows them, but `γ` is then a share of a sum and may fall with their number.
* With many acts at a place `γ` falls with their number too, and this is real: with more unknown acts than time the box rule tries them all, and the Bayes-optimal agent a few (by hand).
* The fitted doubt is for one unknown act beside a known one. For several it is right act by act only if tries don't share weights, and with an end to the life not exactly even then (Gittins' rule needs a discount).
* Chance in the pay isn't there. It takes the digits out of the answer, and then a bound in nats per price is the one to look for.
* `law_near` asks for the two losses to have a mean.

Not new in kind: turning signs is the usual two-worlds argument; `q` is the reservation price of Weitzman (1979) and Gittins and Jones (1974); that optimism passes by a dear question with a rich answer is known (Russo and Van Roy 2014, whose ratio sets regret against bits). `door` is `UntilWrongAccount.Trap` with signs. `rule_most` and `most` are bookkeeping. `NoChance.price_needed` and `NearBayes.price_needed` said that a cheap teller breaks a bound; here it is a factor, and for one agent that does it.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace BayesFactor
open Ladder
open UntilWrong (Step)

variable {X A k : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A]

/-! ### Known moves, no chance, pay that is linear in keys -/

/-- `base` is the part of the pay that is known, `φ` the keys of the part that isn't. -/
structure Ground (X A k : Type*) where
  base : X → A → ℝ
  φ : X → A → k → ℝ
  next : X → A → X

namespace Ground
variable (G : Ground X A k)

def pay (w : k → ℝ) (x : X) (a : A) : ℝ := G.base x a + G.φ x a ⬝ᵥ w

/-- What goes on the record. -/
def step (w : k → ℝ) (x : X) (a : A) : Step X A := ⟨x, a, G.pay w x a, G.next x a⟩

/-- The life under weights `w`. The record holds the pays. -/
def life (w : k → ℝ) : Life (List (Step X A) × X) A Unit where
  p _ _ _ := 1
  next h a _ := (G.step w h.2 a :: h.1, G.next h.2 a)
  pay h a _ := G.pay w h.2 a
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- The best that can be had if one is told `w`. -/
noncomputable def told (w : k → ℝ) : ℕ → X → ℝ
  | 0, _ => 0
  | n + 1, x => univ.sup' univ_nonempty fun a => G.pay w x a + told w n (G.next x a)

/-- What act `a` gives away for good. -/
noncomputable def gap (w : k → ℝ) (n : ℕ) (x : X) (a : A) : ℝ := G.told w (n + 1) x - (G.pay w x a + G.told w n (G.next x a))

/-- What `π` is behind who is told. `π` acts on the record and is one and the same for all `w`. -/
noncomputable def lost (w : k → ℝ) (π : ℕ → List (Step X A) × X → A) (n : ℕ) (h : List (Step X A) × X) : ℝ := G.told w n h.2 - earn (G.life w) π n h

variable {G}

lemma told_best (w : k → ℝ) : ∀ n h, best (G.life w) n h = G.told w n h.2
  | 0, _ => rfl
  | n + 1, h => by
    have e : (fun a => ∑ o, (G.life w).p h a o * ((G.life w).pay h a o + best (G.life w) n ((G.life w).next h a o))) = fun a => G.pay w h.2 a + G.told w n (G.next h.2 a) := by
      funext a; simp only [univ_unique, sum_singleton, told_best w n]; simp [life]
    change univ.sup' univ_nonempty _ = univ.sup' univ_nonempty _
    rw [e]

lemma gap_nonneg (w : k → ℝ) (n x) (a : A) : 0 ≤ G.gap w n x a := sub_nonneg.2 (le_sup' (fun a => G.pay w x a + G.told w n (G.next x a)) (mem_univ a))

lemma lost_zero (w : k → ℝ) (π h) : G.lost w π 0 h = 0 := sub_self 0

lemma lost_succ (w : k → ℝ) (π n R x) : G.lost w π (n + 1) (R, x) = G.gap w n x (π n (R, x)) + G.lost w π n (G.step w x (π n (R, x)) :: R, G.next x (π n (R, x))) := by
  simp only [lost, earn, gap, univ_unique, sum_singleton]; simp only [life]; ring

lemma lost_nonneg (w : k → ℝ) (π) : ∀ n h, 0 ≤ G.lost w π n h
  | 0, h => (lost_zero w π h).ge
  | n + 1, (R, x) => by rw [lost_succ]; exact add_nonneg (gap_nonneg _ _ _ _) (lost_nonneg w π n _)

variable (G)

/-- The weights an act's pay speaks of. -/
noncomputable def supp (x : X) (a : A) : Finset k := {i | G.φ x a i ≠ 0}

/-- The weights spent by a record when act `a` at `x` spends `C x a`; with `supp` for `C`, those any pay on it spoke of. -/
noncomputable def touched (C : X → A → Finset k) : List (Step X A) → Finset k
  | [] => ∅
  | s :: R => C s.x s.a ∪ touched C R

variable {G}

/-- On a road (no act changes where one gets) an act gives away at least what each other act pays more, -/
lemma road_ge {nx : X → X} (hn : ∀ x a, G.next x a = nx x) (w : k → ℝ) (n x) (a b : A) : G.pay w x b - G.pay w x a ≤ G.gap w n x a := by
  have := le_sup' (fun a => G.pay w x a + G.told w n (G.next x a)) (mem_univ b)
  simp only [gap, told, hn] at this ⊢; linarith

/-- and no more than the most of that. -/
lemma road_le {nx : X → X} (hn : ∀ x a, G.next x a = nx x) (w : k → ℝ) (n x) (a : A) {y : ℝ} (h : ∀ b, G.pay w x b ≤ G.pay w x a + y) : G.gap w n x a ≤ y := by
  rw [gap, sub_le_iff_le_add, told]
  refine sup'_le _ _ fun b _ => ?_
  have := h b; simp only [hn]; linarith
end Ground

attribute [irreducible] Ground.gap Ground.lost

/-! ### Turning signs -/

/-- `w` with the sign turned where `ε` says so, outside `T`. -/
noncomputable def turn (T : Finset k) (ε : k → Bool) (w : k → ℝ) (i : k) : ℝ := if i ∉ T ∧ ε i = true then -w i else w i

/-- The mean over all signs outside `T`. -/
noncomputable def av (T : Finset k) (F : (k → ℝ) → ℝ) (w : k → ℝ) : ℝ := (∑ ε : k → Bool, F (turn T ε w)) / 2 ^ Fintype.card k

variable {T T' : Finset k} {F F' : (k → ℝ) → ℝ} {w : k → ℝ}

lemma turn_abs (ε i) : |turn T ε w i| = |w i| := by unfold turn; split_ifs <;> simp

lemma turn_in {i} (h : i ∈ T) (ε) : turn T ε w i = w i := by simp [turn, h]

lemma av_le (h : ∀ ε, F (turn T ε w) ≤ F' (turn T ε w)) : av T F w ≤ av T F' w := div_le_div_of_nonneg_right (sum_le_sum fun ε _ => h ε) (by positivity)

lemma av_congr (h : ∀ ε, F (turn T ε w) = F' (turn T ε w)) : av T F w = av T F' w := by simp only [av, h]

lemma av_add : av T (fun w => F w + F' w) w = av T F w + av T F' w := by simp only [av, sum_add_distrib, add_div]

lemma av_const (c : ℝ) : av T (fun _ => c) w = c := by simp [av]

lemma av_mul (c : ℝ) : av T (fun w => c * F w) w = c * av T F w := by simp only [av, ← mul_sum, mul_div_assoc]

lemma av_sum {ι : Type*} (s : Finset ι) (F : ι → (k → ℝ) → ℝ) : av T (fun w => ∑ i ∈ s, F i w) w = ∑ i ∈ s, av T (F i) w := by
  simp only [av, sum_div]; rw [sum_comm]

lemma sum_xor (δ : k → Bool) (f : (k → Bool) → ℝ) : ∑ ε : k → Bool, f (fun i => xor (ε i) (δ i)) = ∑ ε, f ε :=
  Fintype.sum_equiv (Function.Involutive.toPerm (fun (ε : k → Bool) i => xor (ε i) (δ i)) fun ε => funext fun i => by simp) _ _ fun _ => rfl

/-- Turning again what may be turned changes nothing. -/
lemma av_nest (h : T ⊆ T') : av T (av T' F) w = av T F w := by
  have e : ∀ ε ε', turn T' ε' (turn T ε w) = turn T (fun i => xor (ε i) (decide (i ∉ T') && ε' i)) w := fun ε ε' => by
    funext i
    by_cases h1 : i ∈ T'
    · simp [turn, h1]
    · have h2 : i ∉ T := fun h3 => h1 (h h3)
      cases h3 : ε i <;> cases h4 : ε' i <;> simp [turn, h1, h2, h3, h4]
  simp only [av, e, ← sum_div]
  rw [sum_comm]
  simp only [sum_xor (fun i => decide (i ∉ T') && _) fun ε => F (turn T ε w)]
  simp

lemma av_odd {i} (h : i ∉ T) : av T (fun w => w i) w = 0 := by
  have h1 := sum_xor (fun j => decide (j = i)) fun ε => turn T ε w i
  have h2 : ∀ ε : k → Bool, turn T (fun j => xor (ε j) (decide (j = i))) w i = -turn T ε w i := fun ε => by cases h3 : ε i <;> simp [turn, h, h3]
  simp only [h2, sum_neg_distrib] at h1
  have h3 : ∑ ε : k → Bool, turn T ε w i = 0 := by linarith
  simp only [av, h3, zero_div]

/-! ### What an act gives away for each weight it speaks of -/

section Factor
variable {G : Ground X A k} {π σ : ℕ → List (Step X A) × X → A} {I : ℕ → List (Step X A) → X → Prop} {u v : k → ℝ} {C : X → A → Finset k}

lemma step_turn (hC : ∀ x a, G.supp x a ⊆ C x a) (x a) (T : Finset k) (ε) (w : k → ℝ) : G.step (turn (C x a ∪ T) ε w) x a = G.step w x a := by
  have : G.pay (turn (C x a ∪ T) ε w) x a = G.pay w x a := by
    unfold Ground.pay; congr 1
    refine sum_congr rfl fun i _ => ?_
    by_cases hi : G.φ x a i = 0
    · rw [hi, zero_mul, zero_mul]
    · rw [turn_in (mem_union_left _ (hC x a (by simpa [Ground.supp] using hi)))]
  rw [Ground.step, this, Ground.step]

/-- One act, in the mean over the signs of what wasn't spoken of. -/
lemma one_act (hC : ∀ x a, G.supp x a ⊆ C x a) (n R x) (w : k → ℝ) {a : A} (ha : π n (R, x) = a) : av (Ground.touched C R) (fun w => G.lost w π (n + 1) (R, x)) w = av (Ground.touched C R) (fun w => G.gap w n x a) w +
    av (Ground.touched C R) (fun w' => av (C x a ∪ Ground.touched C R) (fun w'' => G.lost w'' π n (G.step w' x a :: R, G.next x a)) w') w := by
  have e : (fun w => G.lost w π (n + 1) (R, x)) = fun w => G.gap w n x a + G.lost w π n (G.step w x a :: R, G.next x a) := by
    funext w; rw [Ground.lost_succ, ha]
  rw [e, av_add]
  refine congrArg _ ((av_nest (T := Ground.touched C R) (T' := C x a ∪ Ground.touched C R) subset_union_right (F := fun w => G.lost w π n (G.step w x a :: R, G.next x a))).symm.trans ?_)
  refine av_congr fun ε => av_congr fun ε' => ?_
  rw [step_turn hC]

/-- **From below.** At each act of `σ` the mean price, over the signs of all that wasn't spoken of yet, is at least what the weights it now speaks of are worth, `u`. Then `σ` loses `u` for each weight that every way speaks of. `I` holds on `σ`'s records. -/
theorem least (hC : ∀ x a, G.supp x a ⊆ C x a) (hu : ∀ i, 0 ≤ u i) (hI : ∀ n R x w, I (n + 1) R x → I n (G.step w x (σ n (R, x)) :: R) (G.next x (σ n (R, x))))
    (dear : ∀ n R x w, (∀ i, |w i| = v i) → I (n + 1) R x → ∑ i ∈ C x (σ n (R, x)) \ Ground.touched C R, u i ≤ av (Ground.touched C R) (fun w => G.gap w n x (σ n (R, x))) w)
    {must : ℕ → X → Finset k} (h0 : ∀ x, must 0 x = ∅) (hm : ∀ n x a, must (n + 1) x ⊆ C x a ∪ must n (G.next x a)) :
    ∀ n R x w, (∀ i, |w i| = v i) → I n R x → ∑ i ∈ must n x \ Ground.touched C R, u i ≤ av (Ground.touched C R) (fun w => G.lost w σ n (R, x)) w
  | 0, R, x, w, _, _ => by rw [h0]; simp [Ground.lost_zero, av_const]
  | n + 1, R, x, w, hw, h => by
    have h1 := dear n R x w hw h
    have h7 := fun w => hI n R x w h
    rw [one_act hC n R x w rfl]
    generalize σ n (R, x) = a at h1 h7 ⊢
    have h2 : ∑ i ∈ must n (G.next x a) \ (C x a ∪ Ground.touched C R), u i ≤ av (Ground.touched C R) (fun w' => av (C x a ∪ Ground.touched C R) (fun w'' => G.lost w'' σ n (G.step w' x a :: R, G.next x a)) w') w := by
      refine (av_const (T := Ground.touched C R) (w := w) (∑ i ∈ must n (G.next x a) \ (C x a ∪ Ground.touched C R), u i)).ge.trans ?_
      exact av_le fun ε => least hC hu hI dear h0 hm n (G.step (turn (Ground.touched C R) ε w) x a :: R) (G.next x a) (turn (Ground.touched C R) ε w) (fun i => (turn_abs ε i).trans (hw i)) (h7 _)
    refine le_trans ?_ (add_le_add h1 h2)
    rw [← sum_union (disjoint_left.2 fun i h3 h4 => (mem_sdiff.1 h4).2 (mem_union_left _ (mem_sdiff.1 h3).1))]
    refine sum_le_sum_of_subset_of_nonneg (fun i hi => ?_) fun i _ _ => hu i
    obtain ⟨h3, h4⟩ := mem_sdiff.1 hi
    by_cases h5 : i ∈ C x a
    · exact mem_union_left _ (mem_sdiff.2 ⟨h5, h4⟩)
    · exact mem_union_right _ (mem_sdiff.2 ⟨(mem_union.1 (hm n x a h3)).resolve_left h5, fun h6 => (mem_union.1 h6).elim h5 h4⟩)

/-- **From above**, for one `w`. If the own acts give away at most `U` for each weight they are the first to speak of, all of it is at most `U` for each weight that may be met. -/
theorem most {C : X → A → Finset k} {U : k → ℝ} {J : List (Step X A) → Prop} (hU : ∀ i, 0 ≤ U i) (hJ : ∀ R x a, J R → J (G.step w x a :: R))
    (cheap : ∀ n R x, J R → G.gap w n x (π n (R, x)) ≤ ∑ i ∈ C x (π n (R, x)) \ Ground.touched C R, U i)
    {may : ℕ → X → Finset k} (hm : ∀ n x a, C x a ∪ may n (G.next x a) ⊆ may (n + 1) x) :
    ∀ n R x, J R → G.lost w π n (R, x) ≤ ∑ i ∈ may n x \ Ground.touched C R, U i
  | 0, R, x, _ => by rw [Ground.lost_zero]; exact sum_nonneg fun i _ => hU i
  | n + 1, R, x, h => by
    rw [Ground.lost_succ]
    have h1 := cheap n R x h
    generalize π n (R, x) = a at h1 ⊢
    refine (add_le_add h1 (most hU hJ cheap hm n (G.step w x a :: R) (G.next x a) (hJ R x a h))).trans ?_
    change _ + ∑ i ∈ may n (G.next x a) \ (C x a ∪ Ground.touched C R), U i ≤ _
    rw [← sum_union (disjoint_left.2 fun i h3 h4 => (mem_sdiff.1 h4).2 (mem_union_left _ (mem_sdiff.1 h3).1))]
    refine sum_le_sum_of_subset_of_nonneg (fun i hi => ?_) fun i _ _ => hU i
    rcases mem_union.1 hi with h3 | h3 <;> obtain ⟨h4, h5⟩ := mem_sdiff.1 h3
    · exact mem_sdiff.2 ⟨hm n x a (mem_union_left _ h4), h5⟩
    · exact mem_sdiff.2 ⟨hm n x a (mem_union_right _ h4), fun h6 => h5 (mem_union_right _ h6)⟩
end Factor

/-! ### Critic plus doubt, on the record -/

section Rule
variable (G : Ground X A k)

/-- The forecast of the weights: what the last pay that spoke of `i` says, if keys speak of one weight each; 0 if none did. -/
noncomputable def read : List (Step X A) → k → ℝ
  | [], _ => 0
  | s :: R, i => if G.φ s.x s.a i = 0 then read R i else (s.r - G.base s.x s.a) / G.φ s.x s.a i

/-- Forecast plus doubt: `S i` for each weight no pay spoke of. A function of the record. -/
noncomputable def claim (S : k → ℝ) (R : List (Step X A)) (x : X) (a : A) : ℝ :=
  G.base x a + G.φ x a ⬝ᵥ read G R + ∑ i ∈ (Ground.touched G.supp R)ᶜ, |G.φ x a i| * S i

/-- An agent that takes an act of the largest claim. On a road that is all of critic plus doubt with the memory held still: what comes later is the same for all acts. -/
def Greedy (S : k → ℝ) (π : ℕ → List (Step X A) × X → A) : Prop := ∀ n R x b, claim G S R x b ≤ claim G S R x (π n (R, x))

variable {G} {S : k → ℝ} {b : ℝ} {nx : X → X} {π σ : ℕ → List (Step X A) × X → A}

lemma read_out {i} : ∀ {R}, i ∉ Ground.touched G.supp R → read G R i = 0
  | [], _ => rfl
  | s :: R, h => by
    obtain ⟨h1, h2⟩ := not_or.1 (mem_union.not.1 h)
    rw [read, ite_eq_left (by simpa [Ground.supp] using h1), read_out h2]

lemma dot_one {w : k → ℝ} {f : k → ℝ} {i} (hi : f i ≠ 0) (h : ∀ i j, f i ≠ 0 → f j ≠ 0 → i = j) : f ⬝ᵥ w = f i * w i :=
  sum_eq_single i (fun j _ hj => by rw [show f j = 0 from by_contra fun h1 => hj (h j i h1 hi), zero_mul]) (by simp)

/-- If each key speaks of one weight, the forecast is right for all that were spoken of. -/
lemma read_in {w : k → ℝ} (own : ∀ x a i j, G.φ x a i ≠ 0 → G.φ x a j ≠ 0 → i = j) (R x a) (h : ∀ i ∈ Ground.touched G.supp R, read G R i = w i) : ∀ i ∈ Ground.touched G.supp (G.step w x a :: R), read G (G.step w x a :: R) i = w i := fun i hi => by
  rw [read]
  by_cases h0 : G.φ x a i = 0
  · rw [ite_eq_left (show G.φ (G.step w x a).x (G.step w x a).a i = 0 from h0)]
    exact h i ((mem_union.1 hi).resolve_left fun h1 => (mem_filter.1 h1).2 h0)
  · rw [ite_eq_right (show ¬G.φ (G.step w x a).x (G.step w x a).a i = 0 from h0)]
    change (G.base x a + G.φ x a ⬝ᵥ w - G.base x a) / G.φ x a i = w i
    rw [dot_one h0 (own x a), add_sub_cancel_left, mul_div_cancel_left₀ _ h0]

lemma claim_sub {w : k → ℝ} {R} (h : ∀ i ∈ Ground.touched G.supp R, read G R i = w i) (x a) : claim G S R x a = G.pay w x a + ∑ i ∈ (Ground.touched G.supp R)ᶜ, (|G.φ x a i| * S i - G.φ x a i * w i) := by
  have e : ∀ f : k → ℝ, G.φ x a ⬝ᵥ f = ∑ i ∈ Ground.touched G.supp R, G.φ x a i * f i + ∑ i ∈ (Ground.touched G.supp R)ᶜ, G.φ x a i * f i := fun f => (sum_add_sum_compl _ _).symm
  rw [claim, Ground.pay, e, e w, sum_sub_distrib, sum_congr rfl fun i hi => by rw [h i hi],
    sum_congr (s₂ := (Ground.touched G.supp R)ᶜ) rfl fun i hi => by rw [read_out (mem_compl.1 hi), mul_zero]]
  simp only [sum_const_zero]; ring

/-- **The rule**, on a road with keys of one weight each: `2 b S i` for each weight it may meet, for each `w` in the box. No √d, no length. -/
theorem rule_most (hn : ∀ x a, G.next x a = nx x) (own : ∀ x a i j, G.φ x a i ≠ 0 → G.φ x a j ≠ 0 → i = j) (hb : ∀ x a i, |G.φ x a i| ≤ b) (hπ : Greedy G S π) {w : k → ℝ} (hw : ∀ i, |w i| ≤ S i)
    {may : ℕ → X → Finset k} (hm : ∀ n x a, G.supp x a ∪ may n (G.next x a) ⊆ may (n + 1) x) (n x) : G.lost w π n ([], x) ≤ ∑ i ∈ may n x, 2 * b * S i := by
  have hS : ∀ i, 0 ≤ S i := fun i => (abs_nonneg _).trans (hw i)
  have h0 : ∀ i, 0 ≤ 2 * b * S i := fun i => by have := (abs_nonneg _).trans (hb x (π 0 ([], x)) i); have := hS i; positivity
  refine (most (C := G.supp) (J := fun R => ∀ i ∈ Ground.touched G.supp R, read G R i = w i) h0 (fun R x a => read_in own R x a) (fun n R x h => ?_) hm n [] x (fun i hi => absurd hi (notMem_empty i))).trans (by simp [Ground.touched])
  have h1 := hπ n R x
  generalize π n (R, x) = a at h1 ⊢
  have h2 : ∀ x a i, |G.φ x a i * w i| ≤ |G.φ x a i| * S i := fun x a i => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hw i) (abs_nonneg _)
  refine Ground.road_le hn w n x a fun c => ?_
  have h3 := h1 c
  rw [claim_sub h, claim_sub h] at h3
  have h4 : 0 ≤ ∑ i ∈ (Ground.touched G.supp R)ᶜ, (|G.φ x c i| * S i - G.φ x c i * w i) := sum_nonneg fun i _ => sub_nonneg.2 ((le_abs_self _).trans (h2 x c i))
  have h5 : ∑ i ∈ (Ground.touched G.supp R)ᶜ, (|G.φ x a i| * S i - G.φ x a i * w i) ≤ ∑ i ∈ G.supp x a \ Ground.touched G.supp R, 2 * b * S i := by
    rw [← sum_subset (s₁ := G.supp x a \ Ground.touched G.supp R) (fun i hi => mem_compl.2 (mem_sdiff.1 hi).2) fun i h6 h7 => ?_]
    · refine sum_le_sum fun i _ => ?_
      have h6 := neg_le_of_abs_le (h2 x a i)
      have h7 := mul_le_mul_of_nonneg_right (hb x a i) (hS i)
      linarith
    · have : G.φ x a i = 0 := by_contra fun h8 => h7 (mem_sdiff.2 ⟨mem_filter.2 ⟨mem_univ i, h8⟩, mem_compl.1 h6⟩)
      simp [this]
  linarith
end Rule
/-! ### Forks on a road: near Bayes -/

section Forks
variable {G : Ground X Bool k} {nx : X → X} {c : X → k} {S v : k → ℝ} {b γ : ℝ} {π σ : ℕ → List (Step X Bool) × X → Bool}

/-- The weights a road speaks of in `n` places. -/
def met (nx : X → X) (c : X → k) : ℕ → X → Finset k
  | 0, _ => ∅
  | n + 1, x => {c x} ∪ met nx c n (nx x)

/-- **Every agent**, the Bayes-optimal one too, on a road of forks. Place `x` speaks of the one weight `c x`; the acts differ by at least 1 in how they do, and by at most the part `1 - 2γ` of what is unknown in what is known. Then in the mean over signs each weight met costs `γ` times its size. -/
theorem forks_least (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (hγ : 0 ≤ γ)
    (far : ∀ x, 1 ≤ |G.φ x true (c x) - G.φ x false (c x)|)
    (even : ∀ x, |G.base x true - G.base x false| ≤ (1 - 2 * γ) * (|G.φ x true (c x) - G.φ x false (c x)| * v (c x)))
    (σ) (n x) (w : k → ℝ) (hw : ∀ i, |w i| = v i) : γ * ∑ i ∈ met nx c n x, v i ≤ av ∅ (fun w => G.lost w σ n ([], x)) w := by
  have hv : ∀ i, 0 ≤ v i := fun i => hw i ▸ abs_nonneg _
  have := least (G := G) (σ := σ) (C := fun x _ => {c x}) (I := fun _ _ _ => True) (u := fun i => γ * v i) (v := v)
    (fun x a i hi => mem_singleton.2 (hc x a i (mem_filter.1 hi).2)) (fun i => mul_nonneg hγ (hv i)) (fun _ _ _ _ _ => trivial) (fun n R x w hw _ => ?_)
    (must := met nx c) (fun _ => rfl) (fun n x a => by rw [met, hn]) n [] x w hw trivial
  · simpa [Ground.touched, mul_sum] using this
  · generalize σ n (R, x) = a
    set T := Ground.touched (fun x _ => {c x}) R
    by_cases hT : c x ∈ T
    · rw [sdiff_eq_empty_iff_subset.2 (singleton_subset_iff.2 hT), sum_empty, ← av_const (T := T) (w := w) 0]
      exact av_le fun ε => Ground.gap_nonneg _ _ _ _
    · rw [sdiff_eq_self_of_disjoint (disjoint_singleton_left.2 hT), sum_singleton]
      have pay : ∀ w a, G.pay w x a = G.base x a + G.φ x a (c x) * w (c x) := fun w a => by
        rw [Ground.pay]; congr 1
        exact sum_eq_single (c x) (fun j _ hj => by rw [show G.φ x a j = 0 from by_contra fun h1 => hj (hc x a j h1), zero_mul]) (by simp)
      set δ := G.φ x (!a) (c x) - G.φ x a (c x) with hδ
      set K := G.base x (!a) - G.base x a with hK
      have h1 : 1 ≤ |δ| := by have := far x; cases a <;> simpa [hδ, abs_sub_comm] using this
      have h2 : |K| ≤ (1 - 2 * γ) * (|δ| * v (c x)) := by have := even x; cases a <;> simpa [hδ, hK, abs_sub_comm] using this
      have h3 : ∀ w, K + δ * w (c x) ≤ G.gap w n x a := fun w => by
        have := Ground.road_ge hn w n x a (!a); rw [pay, pay] at this; rw [hK, hδ]; linarith
      set D := |δ| * v (c x) with hD
      have h4 : v (c x) ≤ D := le_mul_of_one_le_left (hv _) h1
      rcases (hv (c x)).eq_or_lt with h5 | h5
      · rw [← h5, mul_zero, ← av_const (T := T) (w := w) 0]; exact av_le fun ε => Ground.gap_nonneg _ _ _ _
      have h6 : 0 < D := h5.trans_le h4
      have h7 : 2 * γ * D ≤ K + D := by have := neg_le_of_abs_le h2; linarith
      have h8 : av T (fun w => (K + D) / 2 + (K + D) / (2 * D) * δ * w (c x)) w = (K + D) / 2 := by
        rw [av_add, av_const, av_mul, av_odd hT, mul_zero, add_zero]
      refine le_trans ?_ (h8.symm.trans_le (av_le fun ε => ?_))
      · nlinarith [mul_le_mul_of_nonneg_left h4 hγ]
      · have h9 : |δ * turn T ε w (c x)| = D := by rw [abs_mul, turn_abs, hw]
        have h10 : (K + D) / 2 + (K + D) / (2 * D) * δ * turn T ε w (c x) = (K + D) / 2 * (1 + δ * turn T ε w (c x) / D) := by field_simp
        rw [h10]
        rcases abs_choice (δ * turn T ε w (c x)) with h11 | h11 <;> rw [h9] at h11
        · refine le_trans (le_of_eq ?_) (h3 _); rw [← h11, div_self h6.ne']; ring
        · refine le_trans (le_of_eq ?_) (Ground.gap_nonneg _ _ _ _)
          rw [show δ * turn T ε w (c x) = -D by linarith, neg_div, div_self h6.ne']; ring

/-- **Near Bayes.** Signs (`w i = ± S i`): critic plus doubt loses at most `2b/γ` times what any agent on the record loses, the Bayes-optimal one among them. Not a matter of how many weights or how long. -/
theorem forks_near (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (hγ : 0 < γ) (hb : ∀ x a i, |G.φ x a i| ≤ b)
    (far : ∀ x, 1 ≤ |G.φ x true (c x) - G.φ x false (c x)|)
    (even : ∀ x, |G.base x true - G.base x false| ≤ (1 - 2 * γ) * (|G.φ x true (c x) - G.φ x false (c x)| * S (c x)))
    (hπ : Greedy G S π) (σ) (n x) (w : k → ℝ) (hw : ∀ i, |w i| = S i) :
    av ∅ (fun w => G.lost w π n ([], x)) w ≤ 2 * b / γ * av ∅ (fun w => G.lost w σ n ([], x)) w := by
  have h1 := forks_least hn hc hγ.le far even σ n x w hw
  have hb0 : 0 ≤ b := (abs_nonneg _).trans (hb x true (c x))
  have h2 : av ∅ (fun w => G.lost w π n ([], x)) w ≤ ∑ i ∈ met nx c n x, 2 * b * S i := by
    rw [← av_const (T := (∅ : Finset k)) (w := w) (∑ i ∈ met nx c n x, 2 * b * S i)]
    exact av_le fun ε => rule_most hn (fun x a i j hi hj => (hc x a i hi).trans (hc x a j hj).symm) hb hπ (fun i => (turn_abs ε i).trans_le (hw i).le)
      (fun n x a => by rw [met, hn]; exact union_subset_union (fun i hi => mem_singleton.2 (hc x a i (mem_filter.1 hi).2)) subset_rfl) n x
  calc _ ≤ _ := h2
    _ = 2 * b / γ * (γ * ∑ i ∈ met nx c n x, S i) := by rw [← mul_sum]; field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)

/-- Where nothing known sets the acts apart any doubt above 0 does, box or not: `2 b |w i|` for each weight met, for every `w`. -/
theorem even_most (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (hb : ∀ x a i, |G.φ x a i| ≤ b)
    (even : ∀ x, G.base x true = G.base x false) (hS : ∀ i, 0 < S i) (hπ : Greedy G S π) (w : k → ℝ) (n x) :
    G.lost w π n ([], x) ≤ ∑ i ∈ met nx c n x, 2 * b * |w i| := by
  have hb0 : 0 ≤ b := (abs_nonneg _).trans (hb x true (c x))
  have own : ∀ x a i j, G.φ x a i ≠ 0 → G.φ x a j ≠ 0 → i = j := fun x a i j hi hj => (hc x a i hi).trans (hc x a j hj).symm
  refine (most (C := G.supp) (U := fun i => 2 * b * |w i|) (may := met nx c) (J := fun R => ∀ i ∈ Ground.touched G.supp R, read G R i = w i) (fun i => by positivity) (fun R x a => read_in own R x a) (fun n R x h => ?_)
    (fun n x a => by rw [met, hn]; exact union_subset_union (fun i hi => mem_singleton.2 (hc x a i (mem_filter.1 hi).2)) subset_rfl) n [] x (fun i hi => absurd hi (notMem_empty i))).trans (by simp [Ground.touched])
  have h1 := hπ n R x
  generalize π n (R, x) = a at h1 ⊢
  have pay : ∀ a, G.pay w x a = G.base x true + G.φ x a (c x) * w (c x) := fun a => by
    rw [Ground.pay, show G.base x a = G.base x true by cases a <;> simp [even]]; congr 1
    exact sum_eq_single (c x) (fun j _ hj => by rw [show G.φ x a j = 0 from by_contra fun h1 => hj (hc x a j h1), zero_mul]) (by simp)
  have zero : ∀ a i, i ≠ c x → G.φ x a i = 0 := fun a i hi => by_contra fun h => hi (hc x a i h)
  have cl : ∀ a, claim G S R x a = G.pay w x a + if c x ∈ Ground.touched G.supp R then 0 else |G.φ x a (c x)| * S (c x) - G.φ x a (c x) * w (c x) := fun a => by
    rw [claim_sub h]; congr 1
    split_ifs with h2
    · exact sum_eq_zero fun i hi => by rw [zero a i fun h3 => mem_compl.1 hi (h3 ▸ h2)]; simp
    · exact sum_eq_single (c x) (fun j _ hj => by rw [zero a j hj]; simp) fun h3 => absurd (mem_compl.2 h2) h3
  refine Ground.road_le hn w n x a fun d => ?_
  have h3 := h1 d
  rw [cl, cl] at h3
  have h0 : 0 ≤ ∑ i ∈ G.supp x a \ Ground.touched G.supp R, 2 * b * |w i| := sum_nonneg fun i _ => by positivity
  split_ifs at h3 with h2
  · linarith
  by_cases h4 : G.φ x a (c x) = 0
  · have h5 : |G.φ x d (c x)| = 0 := by
      rw [pay, pay, h4] at h3
      have := hS (c x); have := abs_nonneg (G.φ x d (c x)); simp at h3; nlinarith
    rw [pay, pay, h4, abs_eq_zero.1 h5]; linarith
  · have h5 : G.supp x a \ Ground.touched G.supp R = {c x} := by
      ext i; simp only [mem_sdiff, mem_singleton]
      exact ⟨fun h6 => hc x a i (mem_filter.1 h6.1).2, fun h6 => h6 ▸ ⟨mem_filter.2 ⟨mem_univ _, h4⟩, h2⟩⟩
    rw [h5, sum_singleton, pay, pay]
    have h6 : ∀ a, |G.φ x a (c x) * w (c x)| ≤ b * |w (c x)| := fun a => by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hb _ _ _) (abs_nonneg _)
    have h7 := le_of_abs_le (h6 d); have h8 := neg_le_of_abs_le (h6 a)
    linarith
end Forks

/-! ### Other priors -/

section Law
open MeasureTheory
variable {μ : Measure (k → ℝ)}

/-- A prior that doesn't change if signs are turned. -/
def Even (μ : Measure (k → ℝ)) : Prop := ∀ ε, MeasurePreserving (turn ∅ ε) μ μ

/-- Independent weights, each with an even law: signs, a box, Gaussians. -/
lemma even_pi (ν : k → Measure ℝ) [∀ i, IsProbabilityMeasure (ν i)] (h : ∀ i, MeasurePreserving (fun x => -x) (ν i) (ν i)) : Even (Measure.pi ν) := fun ε => by
  have : (turn ∅ ε : (k → ℝ) → k → ℝ) = fun w i => (if ε i = true then fun x => -x else id) (w i) := by
    funext w i; by_cases h : ε i = true <;> simp [turn, h]
  rw [this]
  refine measurePreserving_pi ν ν fun i => ?_
  split_ifs
  exacts [h i, MeasurePreserving.id _]

lemma even_gaussian (s : k → NNReal) : Even (Measure.pi fun i => ProbabilityTheory.gaussianReal 0 (s i)) :=
  even_pi _ fun i => ⟨measurable_neg, by simpa using ProbabilityTheory.gaussianReal_map_neg (μ := 0) (v := s i)⟩

lemma mean_av (h : Even μ) {F : (k → ℝ) → ℝ} (hF : Integrable F μ) : ∫ w, av ∅ F w ∂μ = ∫ w, F w ∂μ := by
  have h1 : ∀ ε : k → Bool, Integrable (fun w => F (turn ∅ ε w)) μ := fun ε => (h ε).integrable_comp_of_integrable hF
  have h2 : ∀ ε : k → Bool, ∫ w, F (turn ∅ ε w) ∂μ = ∫ w, F w ∂μ := fun ε => by
    have h3 := integral_map (h ε).measurable.aemeasurable (f := F) ((h ε).map_eq.symm ▸ hF.aestronglyMeasurable)
    rw [(h ε).map_eq] at h3; exact h3.symm
  simp only [av]
  rw [integral_div, integral_finsetSum _ fun ε _ => h1 ε, sum_congr rfl fun ε _ => h2 ε]
  simp

variable {G : Ground X Bool k} {nx : X → X} {c : X → k} {S : k → ℝ} {b : ℝ} {π σ : ℕ → List (Step X Bool) × X → Bool}

/-- **Near Bayes for each even prior**, Gaussian too, if what is known doesn't set the acts of a fork apart: the factor is `4b`. -/
theorem law_near (hμ : Even μ) (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (hb : ∀ x a i, |G.φ x a i| ≤ b)
    (far : ∀ x, 1 ≤ |G.φ x true (c x) - G.φ x false (c x)|) (even : ∀ x, G.base x true = G.base x false) (hS : ∀ i, 0 < S i) (hπ : Greedy G S π) (n x)
    (h1 : Integrable (fun w => G.lost w π n ([], x)) μ) (h2 : Integrable (fun w => G.lost w σ n ([], x)) μ) :
    ∫ w, G.lost w π n ([], x) ∂μ ≤ 4 * b * ∫ w, G.lost w σ n ([], x) ∂μ := by
  have hb0 : 0 ≤ b := (abs_nonneg _).trans (hb x true (c x))
  rw [← mean_av hμ h1, ← mean_av hμ h2, ← integral_const_mul]
  have i1 : ∀ {F : (k → ℝ) → ℝ}, Integrable F μ → Integrable (av ∅ F) μ := fun {F} hF =>
    (integrable_finsetSum _ fun ε _ => (hμ ε).integrable_comp_of_integrable hF).div_const _
  refine integral_mono (i1 h1) ((i1 h2).const_mul _) fun w => ?_
  have h3 := forks_least hn hc (γ := 1 / 2) (by norm_num) far (fun x => by simp [even]) σ n x w (fun _ => rfl)
  have h4 : av ∅ (fun w => G.lost w π n ([], x)) w ≤ ∑ i ∈ met nx c n x, 2 * b * |w i| := by
    rw [← av_const (T := (∅ : Finset k)) (w := w) (∑ i ∈ met nx c n x, 2 * b * |w i|)]
    exact av_le fun ε => (even_most hn hc hb even hS hπ _ n x).trans (le_of_eq (by simp only [turn_abs]))
  rw [← mul_sum] at h4
  have := mul_le_mul_of_nonneg_left h3 (show 0 ≤ 4 * b by positivity)
  change _ ≤ 4 * b * _
  linarith
end Law
/-! ### One cheap act that tells all: not near Bayes -/

section Ask
variable {d : ℕ} {lam η ε γ : ℝ} {S : Fin d → ℝ} {w : Fin d → ℝ}

/-- `d` forks, each pays `± w i`. Before them one may ask, at price `lam`: the pay then holds all weights, each at a scale of its own. -/
def ask (d : ℕ) (lam η ε : ℝ) : Ground ℕ Bool (Fin d) where
  base x a := if x = 0 ∧ a = true then -lam else 0
  φ x a i := if x = 0 then (if a then η * ε ^ (i : ℕ) else 0) else if x = i + 1 then (if a then 1 else -1) else 0
  next x _ := x + 1

/-- The weight at fork `j`, 0 past the last. -/
def at' (w : Fin d → ℝ) (j : ℕ) : ℝ := ∑ i : Fin d, if j = (i : ℕ) then w i else 0

/-- The weights from fork `j` on, as the answer holds them. -/
def tail (ε : ℝ) (w : Fin d → ℝ) (j : ℕ) : ℝ := ∑ i : Fin d, if j ≤ i then ε ^ ((i : ℕ) - j) * w i else 0

lemma tail_succ (j) : tail ε w j = at' w j + ε * tail ε w (j + 1) := by
  rw [tail, at', tail, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rcases lt_trichotomy j i with h | h | h
  · rw [ite_eq_left h.le, ite_eq_right h.ne, ite_eq_left (Nat.succ_le_of_lt h), show (i : ℕ) - j = (i - (j + 1)) + 1 by omega, pow_succ]; ring
  · simp [h]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]; ring

lemma tail_le (h0 : 0 ≤ ε) (h1 : ε ≤ 1) (j) : |tail ε w j| ≤ ∑ i, |w i| := (abs_sum_le_sum_abs _ _).trans <| sum_le_sum fun i _ => by
  split_ifs
  · rw [abs_mul, abs_of_nonneg (pow_nonneg h0 _)]; exact mul_le_of_le_one_left (abs_nonneg _) (pow_le_one₀ h0 h1)
  · simp

lemma ask_zero (a) : (ask d lam η ε).pay w 0 a = if a then -lam + η * tail ε w 0 else 0 := by
  cases a
  · simp [Ground.pay, ask, dotProduct]
  · simp only [Ground.pay, ask, dotProduct, tail, mul_sum]; simp [mul_assoc]

lemma ask_fork (j a) : (ask d lam η ε).pay w (j + 1) a = (if a then 1 else -1) * at' w j := by
  simp only [Ground.pay, ask, dotProduct, at', mul_sum]
  simp

lemma ask_road : ∀ x a, (ask d lam η ε).next x a = x + 1 := fun _ _ => rfl

/-- **From below.** Any agent, if `γ` times all weights isn't more than the question costs, loses `γ` times all weights in the mean over signs; one that doesn't ask loses that whatever it costs. -/
theorem ask_least (σ : ℕ → List (Step ℕ Bool) × ℕ → Bool) (h0 : 0 ≤ γ) (h1 : γ ≤ 1) (h : (∀ n, σ n ([], 0) = false) ∨ γ * ∑ i, |w i| ≤ lam) :
    γ * ∑ i, |w i| ≤ av ∅ (fun w => (ask d lam η ε).lost w σ (d + 1) ([], 0)) w := by
  have := least (G := ask d lam η ε) (σ := σ) (C := (ask d lam η ε).supp) (I := fun _ R x => x = 0 → R = []) (u := fun i => γ * |w i|) (v := fun i => |w i|)
    (fun _ _ => subset_rfl) (fun i => by positivity) (fun _ _ _ _ _ h => absurd h (Nat.succ_ne_zero _)) (fun n R x w' hw hR => ?_)
    (must := fun n x => univ.filter fun i : Fin d => x ≤ i + 1 ∧ (i : ℕ) + 1 < x + n) (fun x => filter_eq_empty_iff.2 fun i _ => by omega) (fun n x a i hi => ?_) (d + 1) [] 0 w (fun _ => rfl) fun _ => rfl
  · refine le_trans (le_of_eq ?_) this
    rw [mul_sum]; exact sum_congr (by ext i; simp [Ground.touched]) fun _ _ => rfl
  · rcases x with _ | j
    · obtain rfl := hR rfl
      cases ha : σ n ([], 0)
      · rw [show (ask d lam η ε).supp 0 false = ∅ by ext i; simp [Ground.supp, ask], empty_sdiff, sum_empty, ← av_const (T := (∅ : Finset (Fin d))) (w := w') 0]
        exact av_le fun ε => Ground.gap_nonneg _ _ _ _
      · have h2 : γ * ∑ i, |w i| ≤ lam := h.resolve_left fun h => by simp [h n] at ha
        have h3 : av ∅ (fun w => lam + ∑ i : Fin d, -(η * ε ^ (i : ℕ)) * w i) w' = lam := by
          rw [av_add, av_const, av_sum, sum_eq_zero fun i _ => by rw [av_mul, av_odd (notMem_empty i), mul_zero], add_zero]
        refine le_trans ((sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => by positivity).trans ?_) (h3.symm.trans_le (av_le fun ε' => ?_))
        · rwa [← mul_sum]
        · refine le_trans (le_of_eq ?_) (Ground.road_ge (nx := fun x => x + 1) ask_road _ n 0 true false)
          rw [ask_zero, ask_zero]; simp [tail, mul_sum, mul_assoc]; exact add_comm _ _
    · generalize σ n (R, j + 1) = a
      set T := Ground.touched (ask d lam η ε).supp R
      have h5 : ∑ i ∈ (ask d lam η ε).supp (j + 1) a \ T, γ * |w i| ≤ ∑ i ∈ (ask d lam η ε).supp (j + 1) a \ T, |w i| := sum_le_sum fun i _ => mul_le_of_le_one_left (abs_nonneg _) h1
      refine h5.trans ?_
      by_cases h6 : ∃ i ∉ T, (i : ℕ) = j
      · obtain ⟨i, hi, rfl⟩ := h6
        have h7 : ∀ w : Fin d → ℝ, at' w i = w i := fun w => by simp [at', Fin.val_inj]
        rw [show (ask d lam η ε).supp (i + 1) a \ T = {i} by
          ext l; rw [mem_sdiff, mem_singleton]
          constructor
          · rintro ⟨h8, _⟩; by_contra h9; exact (mem_filter.1 h8).2 (by simp [ask]; exact fun h => absurd (Fin.ext h.symm) h9)
          · rintro rfl; exact ⟨mem_filter.2 ⟨mem_univ _, by cases a <;> simp [ask]⟩, hi⟩, sum_singleton]
        have h3 : av T (fun w => |w' i| + -(if a then 1 else -1) * w i) w' = |w' i| := by rw [av_add, av_const, av_mul, av_odd hi, mul_zero, add_zero]
        rw [← hw i]
        refine h3.symm.trans_le (av_le fun ε' => ?_)
        rw [← turn_abs (T := T) ε' i]
        rcases abs_choice (turn T ε' w' i) with h8 | h8 <;> rw [h8]
        · refine le_trans (le_of_eq ?_) (Ground.road_ge (nx := fun x => x + 1) ask_road _ n _ a true)
          rw [ask_fork, ask_fork, h7]; simp; ring
        · refine le_trans (le_of_eq ?_) (Ground.road_ge (nx := fun x => x + 1) ask_road _ n _ a false)
          rw [ask_fork, ask_fork, h7]; simp; ring
      · rw [sum_eq_zero fun i hi => absurd ⟨i, (mem_sdiff.1 hi).2, ?_⟩ h6, ← av_const (T := T) (w := w') 0]
        · exact av_le fun ε => Ground.gap_nonneg _ _ _ _
        · by_contra h8
          exact (mem_filter.1 (mem_sdiff.1 hi).1).2 (by simp [ask]; exact fun h => absurd h.symm h8)
  · obtain ⟨h2, h3⟩ := (mem_filter.1 hi).2
    by_cases h4 : x = i + 1
    · refine mem_union_left _ (mem_filter.2 ⟨mem_univ i, ?_⟩)
      subst h4; cases a <;> simp [ask]
    · refine mem_union_right _ (mem_filter.2 ⟨mem_univ i, ?_, ?_⟩)
      · change x + 1 ≤ _; omega
      · change _ < x + 1 + n; omega

/-- What the answer still says, the forks passed taken off. -/
noncomputable def left (lam η ε : ℝ) : List (Step ℕ Bool) → ℝ
  | [] => 0
  | s :: R => if s.x = 0 then (s.r + lam) / η else (left lam η ε R - (if s.a then 1 else -1) * s.r) / ε

/-- Asks, and goes by the sign of what is left. It acts on the record. -/
noncomputable def asker (lam η ε : ℝ) (_ : ℕ) (h : List (Step ℕ Bool) × ℕ) : Bool := if h.2 = 0 then true else decide (0 ≤ left lam η ε h.1)

/-- Who asks loses next to nothing, for each `w`. -/
theorem asker_most (hη : 0 < η) (h0 : 0 < ε) (h1 : ε ≤ 1) (hl : 0 ≤ lam) :
    (ask d lam η ε).lost w (asker lam η ε) (d + 1) ([], 0) ≤ lam + η * ∑ i, |w i| + d * (2 * ε * ∑ i, |w i|) := by
  set W := ∑ i, |w i|
  have hW : 0 ≤ W := sum_nonneg fun _ _ => abs_nonneg _
  have key : ∀ n R j, left lam η ε R = tail ε w j → (ask d lam η ε).lost w (asker lam η ε) n (R, j + 1) ≤ n * (2 * ε * W) := by
    intro n
    induction n with
    | zero => intro R j _; rw [Ground.lost_zero]; simp
    | succ n ih =>
      intro R j hR
      rw [Ground.lost_succ, show asker lam η ε n (R, j + 1) = decide (0 ≤ tail ε w j) by simp [asker, hR]]
      have h2 := tail_succ (ε := ε) (w := w) j
      have h3 := abs_le.1 (tail_le (w := w) h0.le h1 (j + 1))
      have h4 : (ask d lam η ε).gap w n (j + 1) (decide (0 ≤ tail ε w j)) ≤ 2 * ε * W := by
        refine Ground.road_le (nx := fun x => x + 1) ask_road w n _ _ fun b => ?_
        rw [ask_fork, ask_fork]
        have h5 := mul_le_mul_of_nonneg_left h3.1 h0.le
        have h6 := mul_le_mul_of_nonneg_left h3.2 h0.le
        have h7 := mul_nonneg h0.le hW
        by_cases h8 : 0 ≤ tail ε w j <;> cases b <;> simp only [h8, decide_true, decide_false, ite_true, Bool.false_eq_true, ite_false] <;> linarith
      have h5 := ih ((ask d lam η ε).step w (j + 1) (decide (0 ≤ tail ε w j)) :: R) (j + 1) (by
        change (left lam η ε R - (if decide (0 ≤ tail ε w j) = true then 1 else -1) * (ask d lam η ε).pay w (j + 1) (decide (0 ≤ tail ε w j))) / ε = _
        rw [ask_fork, hR, h2, div_eq_iff h0.ne']; split_ifs <;> ring)
      change _ + (ask d lam η ε).lost w (asker lam η ε) n (_, j + 1 + 1) ≤ _
      push_cast; linarith
  rw [Ground.lost_succ, show asker lam η ε d ([], 0) = true from rfl]
  refine add_le_add (Ground.road_le (nx := fun x => x + 1) ask_road w d _ _ fun b => ?_) (key d _ 0 ?_)
  · have h3 := mul_le_mul_of_nonneg_left (abs_le.1 (tail_le (w := w) h0.le h1 0)).1 hη.le
    have h4 := mul_nonneg hη.le hW
    rw [ask_zero, ask_zero]; cases b <;> simp <;> linarith
  · change ((ask d lam η ε).pay w 0 true + lam) / η = _
    rw [ask_zero, div_eq_iff hη.ne']; simp; ring

/-- Critic plus doubt doesn't ask if the question may not pay for itself in keys. -/
lemma rule_passes {π : ℕ → List (Step ℕ Bool) × ℕ → Bool} (hπ : Greedy (ask d lam η ε) S π) (hη : 0 ≤ η) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) (hS : ∀ i, 0 ≤ S i) (h : η * ∑ i, S i < lam) (n) : π n ([], 0) = false := by
  by_contra h2
  have h3 := hπ n [] 0 false
  rw [Bool.eq_true_of_not_eq_false h2] at h3
  have h4 : ∑ i : Fin d, |η * ε ^ (i : ℕ)| * S i ≤ η * ∑ i, S i := by
    rw [mul_sum]; refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (hS i)
    rw [abs_of_nonneg (by positivity)]; exact mul_le_of_le_one_right hη (pow_le_one₀ h0 h1)
  have c1 : claim (ask d lam η ε) S [] 0 true = -lam + ∑ i : Fin d, |η * ε ^ (i : ℕ)| * S i := by simp [claim, ask, Ground.touched, read, dotProduct]
  have c2 : claim (ask d lam η ε) S [] 0 false = 0 := by simp [claim, ask, Ground.touched, read, dotProduct]
  linarith

/-- **Not near Bayes.** Signs, `d ≥ 1` weights: for each factor `K` there is such a world, where critic plus doubt loses more than `K` times what an agent on the record loses. -/
theorem not_near (hd : 0 < d) {K : ℝ} (hK : 1 ≤ K) : ∃ lam η ε : ℝ, ∀ π, Greedy (ask d lam η ε) (fun _ => 1) π →
    K * av ∅ (fun w => (ask d lam η ε).lost w (asker lam η ε) (d + 1) ([], 0)) (fun _ => 1) < av ∅ (fun w => (ask d lam η ε).lost w π (d + 1) ([], 0)) fun _ => 1 := by
  have h1 : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have hK0 : 0 < K := by linarith
  have hd0 : (0 : ℝ) < d := by linarith
  refine ⟨1 / (4 * K), 1 / (8 * K * d), 1 / (8 * K * d), fun π hπ => ?_⟩
  have h2 : 1 / (8 * K * d) ≤ (1 : ℝ) := by rw [div_le_one (by positivity)]; nlinarith
  have h3 := ask_least (w := fun _ : Fin d => (1 : ℝ)) (γ := 1) (ε := 1 / (8 * K * d)) (η := 1 / (8 * K * d)) (lam := 1 / (4 * K)) π zero_le_one le_rfl
    (Or.inl (rule_passes hπ (by positivity) (by positivity) h2 (fun _ => zero_le_one) (by
      simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      rw [show 1 / (8 * K * d) * (d : ℝ) = 1 / (4 * K) / 2 by field_simp; norm_num]; exact half_lt_self (by positivity))))
  have h4 : av ∅ (fun w => (ask d (1 / (4 * K)) (1 / (8 * K * d)) (1 / (8 * K * d))).lost w (asker (1 / (4 * K)) (1 / (8 * K * d)) (1 / (8 * K * d))) (d + 1) ([], 0)) (fun _ => 1) ≤ 3 / (8 * K) + d / (4 * K) := by
    rw [← av_const (T := (∅ : Finset (Fin d))) (w := fun _ => (1 : ℝ)) (3 / (8 * K) + d / (4 * K))]
    refine av_le fun ε' => (asker_most (by positivity) (by positivity) h2 (by positivity)).trans (le_of_eq ?_)
    simp only [turn_abs, abs_one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    field_simp; ring
  simp only [abs_one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, one_mul] at h3
  refine lt_of_lt_of_le ?_ h3
  calc _ ≤ K * (3 / (8 * K) + d / (4 * K)) := mul_le_mul_of_nonneg_left h4 hK0.le
    _ = 3 / 8 + d / 4 := by field_simp
    _ < _ := by linarith
end Ask

/-! ### A door for good: near Bayes, far from told -/

section Door
def sg (a : Bool) : ℝ := if a then 1 else -1

/-- The first act picks a side for good; one side pays `w`, the other `-w`. -/
def door : Ground (Option Bool) Bool Unit where
  base _ _ := 0
  φ x a _ := sg (x.getD a)
  next x a := some (x.getD a)

lemma door_pay (w : Unit → ℝ) (x a) : door.pay w x a = sg (x.getD a) * w () := by simp [Ground.pay, door, dotProduct]

lemma door_told (w : Unit → ℝ) (b) : ∀ n, door.told w n (some b) = n * (sg b * w ())
  | 0 => by simp [Ground.told]
  | n + 1 => by
    have : (fun a => door.pay w (some b) a + door.told w n (door.next (some b) a)) = fun _ => sg b * w () + n * (sg b * w ()) := by
      funext a; rw [door_pay, show door.next (some b) a = some b from rfl, door_told w b n]; rfl
    rw [Ground.told, this, sup'_const]; push_cast; ring

/-- **Every** agent on the record, the Bayes-optimal one too, is `n` times `|w|` behind who is told, in the mean over signs. So all are within a factor 1 of it, and a bound against being told is empty. -/
theorem door_all (π : ℕ → List (Step (Option Bool) Bool) × Option Bool → Bool) (n) (w : Unit → ℝ) : av ∅ (fun w => door.lost w π (n + 1) ([], none)) w = (n + 1) * |w ()| := by
  have inside : ∀ (w : Unit → ℝ) b n R, door.lost w π n (R, some b) = 0 := by
    intro w b n
    induction n with
    | zero => intro R; exact Ground.lost_zero _ _ _
    | succ n ih =>
      intro R
      rw [Ground.lost_succ, show ∀ a, door.next (some b) a = some b from fun _ => rfl, ih, add_zero, Ground.gap, door_told, door_pay, show ∀ a, door.next (some b) a = some b from fun _ => rfl, door_told, Option.getD_some]
      push_cast; ring
  have h1 : ∀ w : Unit → ℝ, door.told w (n + 1) none = (n + 1) * |w ()| := fun w => by
    have : ∀ a, door.pay w none a + door.told w n (door.next none a) = (n + 1) * (sg a * w ()) := fun a => by
      rw [door_pay, show door.next none a = some a from rfl, door_told]; simp only [Option.getD_none]; ring
    refine le_antisymm (sup'_le _ _ fun a _ => ?_) ?_
    · rw [this]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      cases a <;> simp [sg, le_abs_self, neg_le_abs]
    · rcases abs_choice (w ()) with h | h <;> rw [h]
      · exact le_trans (le_of_eq (by rw [this]; simp [sg])) (le_sup' (fun a => door.pay w none a + door.told w n (door.next none a)) (mem_univ true))
      · exact le_trans (le_of_eq (by rw [this]; simp [sg])) (le_sup' (fun a => door.pay w none a + door.told w n (door.next none a)) (mem_univ false))
  have h2 : av ∅ (fun w => door.lost w π (n + 1) ([], none)) w = av ∅ (fun w' => (n + 1) * |w ()| + -((n + 1) * sg (π n ([], none))) * w' ()) w := av_congr fun ε => by
    rw [Ground.lost_succ, show ∀ a, door.next none a = some a from fun _ => rfl, inside, add_zero, Ground.gap, h1, door_pay, show ∀ a, door.next none a = some a from fun _ => rfl, door_told, turn_abs]
    simp only [Option.getD_none]; ring
  rw [h2, av_add, av_const, av_mul, av_odd (notMem_empty ()), mul_zero, add_zero]
end Door
/-! ### The doubt that fits the prior -/

section Fitted
variable {W : Finset ℝ} {ρ : ℝ → ℝ} {b q : ℝ}

/-- One act pays `b`, the other the unknown `w`, over and over. -/
def arm (b : ℝ) : Ground Unit Bool Unit where
  base _ a := if a then 0 else b
  φ _ a _ := if a then 1 else 0
  next _ _ := ()

lemma arm_pay (v : ℝ) (a) : (arm b).pay (fun _ => v) () a = if a then v else b := by cases a <;> simp [Ground.pay, arm, dotProduct]

lemma arm_gap (v : ℝ) (n a) : (arm b).gap (fun _ => v) n () a = if a then max (b - v) 0 else max (v - b) 0 := by
  have hn : ∀ x a, (arm b).next x a = id x := fun _ _ => rfl
  refine le_antisymm (Ground.road_le hn _ n () a fun c => ?_) ?_
  · rw [arm_pay, arm_pay]
    cases a <;> cases c <;> simp <;> linarith [le_max_left (b - v) 0, le_max_left (v - b) 0, le_max_right (b - v) 0, le_max_right (v - b) 0]
  · have h1 := Ground.road_ge hn (fun _ => v) n () a (!a)
    have h2 := Ground.gap_nonneg (G := arm b) (fun _ => v) n () a
    rw [arm_pay, arm_pay] at h1
    cases a <;> simp at h1 ⊢ <;> constructor <;> linarith

/-- What one try costs in the mean, if the known act pays `b`, -/
noncomputable def tryCost (W : Finset ℝ) (ρ : ℝ → ℝ) (b : ℝ) : ℝ := ∑ v ∈ W, ρ v * max (b - v) 0

/-- and what each time without one does. -/
noncomputable def missCost (W : Finset ℝ) (ρ : ℝ → ℝ) (b : ℝ) : ℝ := ∑ v ∈ W, ρ v * max (v - b) 0

/-- The mean loss under the prior `ρ` on `W`. -/
noncomputable def mean (W : Finset ℝ) (ρ : ℝ → ℝ) (b : ℝ) (π : ℕ → List (Step Unit Bool) × Unit → Bool) (n : ℕ) (R : List (Step Unit Bool)) : ℝ := ∑ v ∈ W, ρ v * (arm b).lost (fun _ => v) π n (R, ())

/-- **Every agent**: the less of one try and of `n` misses. -/
theorem arm_least (hρ : ∀ v, 0 ≤ ρ v) (π) : ∀ (n : ℕ) R, min (tryCost W ρ b) (n * missCost W ρ b) ≤ mean W ρ b π n R
  | 0, R => by simp [mean, Ground.lost_zero]
  | n + 1, R => by
    cases ha : π n (R, ())
    · have h1 : mean W ρ b π (n + 1) R = missCost W ρ b + mean W ρ b π n (⟨(), false, b, ()⟩ :: R) := by
        rw [mean, missCost, mean, ← sum_add_distrib]
        refine sum_congr rfl fun v _ => ?_
        rw [Ground.lost_succ, ha, arm_gap, show (arm b).step (fun _ => v) () false = ⟨(), false, b, ()⟩ by rw [Ground.step, arm_pay]; rfl]
        simp only [Bool.false_eq_true, ite_false, mul_add]
      have h2 : 0 ≤ missCost W ρ b := sum_nonneg fun v _ => mul_nonneg (hρ v) (le_max_right _ _)
      rw [h1]
      refine le_trans ?_ (add_le_add_right (arm_least hρ π n _) _)
      push_cast
      rcases min_choice (tryCost W ρ b) (n * missCost W ρ b) with h | h <;> rw [h]
      · exact (min_le_left _ _).trans (by linarith)
      · exact (min_le_right _ _).trans (by linarith)
    · refine (min_le_left _ _).trans (sum_le_sum fun v _ => mul_le_mul_of_nonneg_left ?_ (hρ v))
      rw [Ground.lost_succ, ha, arm_gap]
      exact le_add_of_nonneg_right (Ground.lost_nonneg _ _ _ _)

/-- Critic plus doubt `q`: takes the unknown act while its claim is no less than `b`. -/
noncomputable def index (b q : ℝ) (_ : ℕ) (h : List (Step Unit Bool) × Unit) : Bool := decide (b ≤ claim (arm b) (fun _ => q) h.1 () true)

lemma claim_known (R : List (Step Unit Bool)) : claim (arm b) (fun _ => q) R () false = b := by simp [claim, arm, dotProduct]

lemma index_greedy : Greedy (arm b) (fun _ => q) (index b q) := fun n R x c => by
  cases x
  by_cases h : b ≤ claim (arm b) (fun _ => q) R () true
  · rw [show index b q n (R, ()) = true from decide_eq_true h]; cases c; exacts [(claim_known R).trans_le h, le_rfl]
  · rw [show index b q n (R, ()) = false from decide_eq_false h]; cases c; exacts [le_rfl, ((not_le.1 h).le).trans_eq (claim_known R).symm]

/-- What the rule loses: one try if `b ≤ q`, else a miss each time. -/
theorem index_mean (n) : mean W ρ b (index b q) (n + 1) [] = if b ≤ q then tryCost W ρ b else (n + 1) * missCost W ρ b := by
  have own : ∀ x a i j, (arm b).φ x a i ≠ 0 → (arm b).φ x a j ≠ 0 → i = j := fun _ _ _ _ _ _ => rfl
  have known : ∀ v n R, () ∈ Ground.touched (arm b).supp R → (∀ i ∈ Ground.touched (arm b).supp R, read (arm b) R i = v) → (arm b).lost (fun _ => v) (index b q) n (R, ()) = 0 := by
    intro v n
    induction n with
    | zero => intro R _ _; exact Ground.lost_zero _ _ _
    | succ n ih =>
      intro R h1 h2
      have h3 : claim (arm b) (fun _ => q) R () true = v := by
        rw [claim_sub (w := fun _ => v) h2, arm_pay, show (Ground.touched (arm b).supp R)ᶜ = ∅ by ext i; simpa using h1]; simp
      rw [Ground.lost_succ, arm_gap]
      have h4 := ih ((arm b).step (fun _ => v) () (index b q n (R, ())) :: R) (mem_union_right _ h1) (read_in (w := fun _ => v) own R () _ h2)
      rw [show (arm b).next () (index b q n (R, ())) = () from rfl, h4, add_zero, index, h3]
      by_cases h5 : b ≤ v
      · simp [h5]
      · simp [h5]; linarith
  have new : ∀ R, Ground.touched (arm b).supp R = ∅ → claim (arm b) (fun _ => q) R () true = q := fun R h => by
    have : read (arm b) R () = 0 := read_out (by simp [h])
    simp only [claim, h, compl_empty, dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit, this]; simp [arm]
  split_ifs with h
  · refine sum_congr rfl fun v _ => ?_
    have h1 : index b q n ([], ()) = true := decide_eq_true (h.trans_eq (new [] rfl).symm)
    rw [Ground.lost_succ, h1, arm_gap, known v n _ (mem_union_left _ (by simp [Ground.supp, arm, Ground.step])) (read_in (w := fun _ => v) own [] () _ (by simp [Ground.touched]))]
    simp
  · have never : ∀ v n R, Ground.touched (arm b).supp R = ∅ → (arm b).lost (fun _ => v) (index b q) n (R, ()) = n * max (v - b) 0 := by
      intro v n
      induction n with
      | zero => intro R _; rw [Ground.lost_zero]; simp
      | succ n ih =>
        intro R hR
        rw [Ground.lost_succ, show index b q n (R, ()) = false from decide_eq_false (by rw [new R hR]; exact h), arm_gap,
          ih _ (by rw [Ground.touched, hR, union_empty]; ext i; simp [Ground.supp, arm, Ground.step])]
        push_cast; ring
    rw [mean, missCost, mul_sum]
    refine sum_congr rfl fun v _ => ?_
    rw [never v _ [] rfl]; push_cast; ring

/-- One try less `n` misses rises with `b`. -/
lemma rises (hρ : ∀ v, 0 ≤ ρ v) (hW : 0 < ∑ v ∈ W, ρ v) (n : ℕ) : StrictMono fun b => tryCost W ρ b - (n + 1) * missCost W ρ b := fun x y h => by
  have e : ∀ b, tryCost W ρ b - missCost W ρ b = b * ∑ v ∈ W, ρ v - ∑ v ∈ W, ρ v * v := fun b => by
    rw [tryCost, missCost, ← sum_sub_distrib, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun v _ => ?_
    rcases le_total b v with h | h
    · rw [max_eq_right (by linarith), max_eq_left (by linarith)]; ring
    · rw [max_eq_left (by linarith), max_eq_right (by linarith)]; ring
  have h1 : missCost W ρ y ≤ missCost W ρ x := sum_le_sum fun v _ => mul_le_mul_of_nonneg_left (max_le_max (by linarith) le_rfl) (hρ v)
  have h2 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) n)
  have h3 := mul_lt_mul_of_pos_right h hW
  have := e x; have := e y
  simp only; linarith

/-- The doubt `q` at which one try costs what `n + 1` misses do. It hangs on the prior and the length, not on `b`. -/
def Fits (W : Finset ℝ) (ρ : ℝ → ℝ) (n : ℕ) (q : ℝ) : Prop := tryCost W ρ q = (n + 1) * missCost W ρ q

/-- There is just one. -/
theorem fits_one (hρ : ∀ v, 0 ≤ ρ v) (hW : 0 < ∑ v ∈ W, ρ v) (n : ℕ) : ∃! q, Fits W ρ n q := by
  have hne : W.Nonempty := by by_contra h; simp [not_nonempty_iff_eq_empty.1 h] at hW
  set f := fun b => tryCost W ρ b - (n + 1) * missCost W ρ b with hf
  have hc : Continuous f := by unfold f tryCost missCost; fun_prop
  have h1 : f (W.min' hne) ≤ 0 := by
    have h2 : tryCost W ρ (W.min' hne) = 0 := sum_eq_zero fun v hv => by rw [max_eq_right (by linarith [W.min'_le v hv]), mul_zero]
    have h3 : 0 ≤ missCost W ρ (W.min' hne) := sum_nonneg fun v _ => mul_nonneg (hρ v) (le_max_right _ _)
    simp only [hf, h2]; nlinarith [Nat.cast_nonneg (α := ℝ) n]
  have h2 : 0 ≤ f (W.max' hne) := by
    have h2 : missCost W ρ (W.max' hne) = 0 := sum_eq_zero fun v hv => by rw [max_eq_right (by linarith [W.le_max' v hv]), mul_zero]
    have h3 : 0 ≤ tryCost W ρ (W.max' hne) := sum_nonneg fun v _ => mul_nonneg (hρ v) (le_max_right _ _)
    simp only [hf, h2]; linarith
  obtain ⟨q, -, hq⟩ := intermediate_value_Icc (W.min'_le_max' hne) hc.continuousOn ⟨h1, h2⟩
  exact ⟨q, sub_eq_zero.1 hq, fun y hy => (rises hρ hW n).injective ((sub_eq_zero.2 hy).trans hq.symm)⟩

/-- **With that doubt critic plus doubt is Bayes-optimal**, whatever the known act pays. -/
theorem fitted_best (hρ : ∀ v, 0 ≤ ρ v) (hW : 0 < ∑ v ∈ W, ρ v) {n} (hq : Fits W ρ n q) (b σ) : mean W ρ b (index b q) (n + 1) [] ≤ mean W ρ b σ (n + 1) [] := by
  refine le_trans (le_of_eq ?_) (arm_least hρ σ (n + 1) [])
  have h0 : tryCost W ρ q - (n + 1) * missCost W ρ q = 0 := sub_eq_zero.2 hq
  rw [index_mean]; push_cast
  split_ifs with h
  · have := (rises hρ hW n).monotone h; simp only [h0] at this
    rw [min_eq_left (by linarith)]
  · have := (rises hρ hW n).monotone (not_le.1 h).le; simp only [h0] at this
    rw [min_eq_right (by linarith)]

/-- Any other doubt `q'` loses more than that one for each `b` between the two. -/
theorem fitted_only (hρ : ∀ v, 0 ≤ ρ v) (hW : 0 < ∑ v ∈ W, ρ v) {n} (hq : Fits W ρ n q) {q' b} (h : q < b ∧ b ≤ q' ∨ q' < b ∧ b < q) :
    mean W ρ b (index b q) (n + 1) [] < mean W ρ b (index b q') (n + 1) [] := by
  have h0 : tryCost W ρ q - (n + 1) * missCost W ρ q = 0 := sub_eq_zero.2 hq
  rw [index_mean, index_mean]
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · have := rises hρ hW n h1; simp only [h0] at this
    rw [ite_eq_right (not_le.2 h1), ite_eq_left h2]; linarith
  · have := rises hρ hW n h2; simp only [h0] at this
    rw [ite_eq_left h2.le, ite_eq_right (not_le.2 h1)]; linarith

/-- **The box doubt has no factor.** `w` is `S` with weight `p`, else `-S`, and the known act pays 0. The box rule loses `(1 - p) S`, who never tries `(n + 1) p S`. -/
theorem box_far {S p : ℝ} (hS : 0 < S) (n : ℕ) :
    mean {S, -S} (fun v => if v = S then p else 1 - p) 0 (index 0 S) (n + 1) [] = (1 - p) * S ∧
    mean {S, -S} (fun v => if v = S then p else 1 - p) 0 (index 0 (-1)) (n + 1) [] = (n + 1) * (p * S) := by
  have h1 : S ≠ -S := fun h => by linarith
  rw [index_mean, index_mean, ite_eq_left hS.le, ite_eq_right (by norm_num), tryCost, missCost, sum_pair h1, sum_pair h1]
  simp [h1.symm, hS.le]
end Fitted
end BayesFactor
end Bamdp

#print axioms Bamdp.BayesFactor.least
#print axioms Bamdp.BayesFactor.most
#print axioms Bamdp.BayesFactor.rule_most
#print axioms Bamdp.BayesFactor.forks_least
#print axioms Bamdp.BayesFactor.forks_near
#print axioms Bamdp.BayesFactor.even_most
#print axioms Bamdp.BayesFactor.even_gaussian
#print axioms Bamdp.BayesFactor.law_near
#print axioms Bamdp.BayesFactor.ask_least
#print axioms Bamdp.BayesFactor.asker_most
#print axioms Bamdp.BayesFactor.not_near
#print axioms Bamdp.BayesFactor.door_all
#print axioms Bamdp.BayesFactor.arm_least
#print axioms Bamdp.BayesFactor.fits_one
#print axioms Bamdp.BayesFactor.fitted_best
#print axioms Bamdp.BayesFactor.fitted_only
#print axioms Bamdp.BayesFactor.box_far
