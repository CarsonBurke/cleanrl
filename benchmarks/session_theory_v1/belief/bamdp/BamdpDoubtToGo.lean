import BamdpBayesFactor

/-!
# What an answer is worth later

`BayesFactor` ends with a rule that never asks, as no claim says an answer is of use later. Here is what such a claim must read. Known moves, no chance, any prior on finitely many `w` (`Doubt`). The state of doubt is the set of `w` that fit the record. An agent acts on that set, the place and the acts left, so on its record. After an act the doubt is one of several sets, one for each pay that may come, and `rest` is the mean over them. The agent isn't told which one it will be: that is the point where `Account.Raised` peeked.

**`U` is the loss in disguise.**
* `disguise`: if no act costs less than `c₀` for each unit it takes off `U`, and some agent's acts cost at most `c₁`, the agent is within `c₁ / c₀` of Bayes, and `U` is the Bayes-optimal loss within the same factor at EVERY doubt and place. So there is no `U` below the loss itself, only shorter ways to write it in some worlds.
* `needs_known`: no such `U`, from both sides and at every doubt, reads doubt and place alone, whatever `c₁ / c₀`. The same weight in doubt at the same place may still cost something or nothing, by what is known of ANOTHER one. A covariance moves by keys alone, so that looking ahead over it tells nothing of `w`; it is safe for that, and too little. The means must be read too.

**Too much is safe, too little is not.**
* `safe`: act by any `U` that some agent does pay for, and you lose no more than `U`, nor more than any one act's price and what it leaves of `U`. `too_high`: `κ ≥ 1` times the Bayes loss costs a factor `κ` at most.
* `half`: exactly HALF the Bayes loss, at every doubt, has no factor that holds for every length (over `n` acts it is `2 ^ n` at most, `too_low` in review/untilwrong). A miss a time for ever, where one try would do; the same for any share below 1 (by hand). So a bound from below bounds Bayes and isn't to be acted by.

**The claim that was missing** (`By held`): what an act pays, and what a plan that reads no more answers earns after THIS answer.
* `foresees`: it loses at most any act's price and what a held plan loses after it. `held_near`: if no answer saves more than `K` times its price, even who reads no answer is within `1 + K`.
* `arm_right`: an unknown act beside a known one, coming back `n` times. Bayes-optimal for any prior, with nothing fitted: loss `min (one try) (n misses)`.
* `doors_right`: Bayes-optimal for `m` doors, loss `(m - 1) + (m - 2) + …`. There what a held plan loses is `n (m - 1)`: useless as a measure and good to act by.

**Where it fails, both ways.** As it reads no later answer. A plan that reads one more is right on all three (`UntilWrongDoubt`), and fails with one unknown more; by hand, so does any fixed number.
* Too much: `overpays`. A question at price `lam`, then an unknown act that comes back. It counts all later misses, though it would itself try once. It asks at any price under half the life, where one try is enough. The Bayes loss is `min (question) (one try) (all misses)`.
* `two_wrong`: two unknown acts, a weight each, no question. It tries the dear one first and loses at least 1, where `2 p` is enough, `p` as small as one likes.
* Too little: `together`. Two clues that tell nothing alone. Any `U` that one clue alone doesn't lower, `held` among them, buys none and loses `L` in the mean, where `2 lam` is enough. `m` coins and their parity do the same to any foresight of fewer than `m` acts (by hand).

**What is left: one's own loss to come.**
* `own_best`: who acts best by its OWN loss to come, read at the doubt after the answer, is Bayes-optimal. `own_near`: within `κ` if no act betters that loss by more than `κ` times its own price. It is enough that this holds along the Bayes agent's way; along one's own way it gives nothing, even with an exact critic (`own_along`, `own_way` in review/untilwrong): who would act wrongly in a room is right to stay out of it.
* `held` errs as it isn't the agent's own: it counts misses the agent won't make, and none of the tries it will.

What it does not say.
* How any `U` here is found. `bayes`, `held` and `own` are defined by going over all that may come.
* That a learned critic comes near its own loss. `own_near` asks for every doubt, place and act, not only for those the agent sees.
* A factor for `own` where it errs. Too low is dangerous (`half`), so an error there is no small thing; the size that does no harm is one in proportion to the price of an act.
* `min (try) (misses)` for more than one unknown act: once one act is known it is right for the other; before that I have only the Bayes equation.
* `door` and forks that don't come back are left out: there all agents, or nearly all, are alike (`BayesFactor.door_all`, `UntilWrongBayes.once`), so they test no `U`. `door`'s `U` is `n |w|`.
* Chance, moves that aren't known, priors that aren't finite.

Not new in kind. `held` less what it is after an answer is the value of information (Howard 1966), and acting by it the knowledge gradient (Gupta and Miescke 1996; Frazier, Powell, Dayanik 2008); that this value isn't concave, so that single answers may be worth nothing, is known there. Price over what is learned is information-directed sampling (Russo and Van Roy 2014). `min (try) (misses)` is Weitzman's and Gittins' trade. `safe` is policy improvement, `own_best` the Bellman equation, and `disguise` is `LossToGo.factor` read at every state.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace DoubtToGo
open UntilWrong (Step)
open BayesFactor

/-- Known moves, no chance, and a prior `ρ` on finitely many weights `W θ`. The state of doubt is the set of `θ` that still fit the record; it needn't be normed. -/
structure Doubt (X A k Θ : Type*) where
  G : Ground X A k
  W : Θ → k → ℝ
  ρ : Θ → ℝ
  nn : ∀ θ, 0 ≤ ρ θ

variable {X A k Θ : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A] [DecidableEq Θ]

namespace Doubt
variable (Q : Doubt X A k Θ)

/-- What act `a` gives away in the mean over the doubt `S`. -/
noncomputable def cost (n : ℕ) (S : Finset Θ) (x : X) (a : A) : ℝ := ∑ θ ∈ S, Q.ρ θ * Q.G.gap (Q.W θ) n x a

/-- The doubt once act `a` paid `r`. -/
noncomputable def cut (S : Finset Θ) (x : X) (a : A) (r : ℝ) : Finset Θ := S.filter fun θ => Q.G.pay (Q.W θ) x a = r

/-- `U` after act `a`, summed over what it may pay. -/
noncomputable def rest (U : ℕ → Finset Θ → X → ℝ) (n : ℕ) (S : Finset Θ) (x : X) (a : A) : ℝ :=
  ∑ r ∈ S.image fun θ => Q.G.pay (Q.W θ) x a, U n (Q.cut S x a r) (Q.G.next x a)

/-- The mean loss of an agent on the record. -/
noncomputable def loss (π : ℕ → List (Step X A) × X → A) (n : ℕ) (S : Finset Θ) (R : List (Step X A)) (x : X) : ℝ := ∑ θ ∈ S, Q.ρ θ * Q.G.lost (Q.W θ) π n (R, x)

/-- What still fits the record. -/
noncomputable def seen (S₀ : Finset Θ) (R : List (Step X A)) : Finset Θ := S₀.filter fun θ => ∀ s ∈ R, Q.G.pay (Q.W θ) s.x s.a = s.r

/-- Who acts on the doubt acts on the record. -/
noncomputable def agent (S₀ : Finset Θ) (α : ℕ → Finset Θ → X → A) (n : ℕ) (h : List (Step X A) × X) : A := α n (Q.seen S₀ h.1) h.2

/-- No act costs less than it takes off `U`. -/
def Below (U : ℕ → Finset Θ → X → ℝ) : Prop := (∀ S x, U 0 S x ≤ 0) ∧ ∀ n S x a, U (n + 1) S x ≤ Q.cost n S x a + Q.rest U n S x a

/-- The acts `α` cost no more than they take off `U`. -/
def Pays (U : ℕ → Finset Θ → X → ℝ) (α : ℕ → Finset Θ → X → A) : Prop := (∀ S x, 0 ≤ U 0 S x) ∧ ∀ n S x, Q.cost n S x (α n S x) + Q.rest U n S x (α n S x) ≤ U (n + 1) S x

/-- `α` takes an act for which price and what it leaves of `U` are least. -/
def By (U : ℕ → Finset Θ → X → ℝ) (α : ℕ → Finset Θ → X → A) : Prop := ∀ n S x a, Q.cost n S x (α n S x) + Q.rest U n S x (α n S x) ≤ Q.cost n S x a + Q.rest U n S x a

/-- The least mean loss there is. -/
noncomputable def bayes : ℕ → Finset Θ → X → ℝ
  | 0, _, _ => 0
  | n + 1, S, x => univ.inf' univ_nonempty fun a => Q.cost n S x a + Q.rest (fun _ => bayes n) n S x a

/-- The least mean loss of a plan that reads no answer. -/
noncomputable def held : ℕ → Finset Θ → X → ℝ
  | 0, _, _ => 0
  | n + 1, S, x => univ.inf' univ_nonempty fun a => Q.cost n S x a + held n S (Q.G.next x a)

variable {Q} {U V : ℕ → Finset Θ → X → ℝ} {α β : ℕ → Finset Θ → X → A} {S S₀ : Finset Θ}

lemma cost_nonneg (n S x a) : 0 ≤ Q.cost n S x a := sum_nonneg fun θ _ => mul_nonneg (Q.nn θ) (Ground.gap_nonneg _ _ _ _)

lemma sum_cut (S : Finset Θ) (x : X) (a : A) (f : Θ → ℝ) : ∑ r ∈ S.image fun θ => Q.G.pay (Q.W θ) x a, ∑ θ ∈ Q.cut S x a r, f θ = ∑ θ ∈ S, f θ :=
  sum_fiberwise_of_maps_to (fun _ h => mem_image_of_mem _ h) f

lemma rest_mono {n x a} (h : ∀ r, U n (Q.cut S x a r) (Q.G.next x a) ≤ V n (Q.cut S x a r) (Q.G.next x a)) : Q.rest U n S x a ≤ Q.rest V n S x a := sum_le_sum fun r _ => h r

lemma rest_mul (c : ℝ) (n x a) : Q.rest (fun n S x => c * U n S x) n S x a = c * Q.rest U n S x a := by simp only [rest, mul_sum]

lemma loss_succ (π : ℕ → List (Step X A) × X → A) (n S R x) : Q.loss π (n + 1) S R x = Q.cost n S x (π n (R, x)) +
    ∑ r ∈ S.image fun θ => Q.G.pay (Q.W θ) x (π n (R, x)), Q.loss π n (Q.cut S x (π n (R, x)) r) (⟨x, π n (R, x), r, Q.G.next x (π n (R, x))⟩ :: R) (Q.G.next x (π n (R, x))) := by
  simp only [loss, cost, Ground.lost_succ, mul_add, sum_add_distrib]
  congr 1
  rw [← sum_cut (Q := Q) S x (π n (R, x))]
  refine sum_congr rfl fun r _ => sum_congr rfl fun θ h => ?_
  rw [Ground.step, (mem_filter.1 h).2]

/-- Every agent on the record loses `U`. -/
theorem below_all (h : Q.Below U) (π : ℕ → List (Step X A) × X → A) : ∀ n S R x, U n S x ≤ Q.loss π n S R x
  | 0, S, R, x => (h.1 S x).trans (by simp [loss, Ground.lost_zero])
  | n + 1, S, R, x => by
    rw [loss_succ]
    exact (h.2 n S x _).trans (add_le_add_right (sum_le_sum fun r _ => below_all h π n _ _ _) _)

lemma seen_cons (R x a r y) : Q.seen S₀ (⟨x, a, r, y⟩ :: R) = Q.cut (Q.seen S₀ R) x a r := by
  ext θ; simp only [seen, cut, mem_filter, List.forall_mem_cons]; tauto

lemma seen_nil : Q.seen S₀ [] = S₀ := by simp [seen]

/-- An agent that pays for what it takes off `U` loses no more than `U`. -/
theorem pays_all (h : Q.Pays U α) (S₀) : ∀ n R x, Q.loss (Q.agent S₀ α) n (Q.seen S₀ R) R x ≤ U n (Q.seen S₀ R) x
  | 0, R, x => le_trans (by simp [loss, Ground.lost_zero]) (h.1 _ x)
  | n + 1, R, x => by
    rw [loss_succ, show Q.agent S₀ α n (R, x) = α n (Q.seen S₀ R) x from rfl]
    refine le_trans (add_le_add_right (sum_le_sum fun r _ => ?_) _) (h.2 n _ x)
    have := pays_all h S₀ n (⟨x, α n (Q.seen S₀ R) x, r, Q.G.next x (α n (Q.seen S₀ R) x)⟩ :: R) (Q.G.next x (α n (Q.seen S₀ R) x))
    rwa [seen_cons] at this

lemma pays_start (h : Q.Pays U α) (n S x) : Q.loss (Q.agent S α) n S [] x ≤ U n S x := by simpa only [seen_nil] using pays_all h S n [] x

lemma bayes_succ (n S x) : Q.bayes (n + 1) S x = univ.inf' univ_nonempty fun a => Q.cost n S x a + Q.rest Q.bayes n S x a := rfl

lemma bayes_below : Q.Below Q.bayes := ⟨fun _ _ => le_rfl, fun n S x a => inf'_le _ (mem_univ a)⟩

lemma bayes_pays (h : Q.By Q.bayes α) : Q.Pays Q.bayes α := ⟨fun _ _ => le_rfl, fun n S x => by rw [bayes_succ]; exact le_inf' _ _ fun a _ => h n S x a⟩

lemma by_exists (Q : Doubt X A k Θ) (U) : ∃ α, Q.By U α := by
  have : ∀ n S x, ∃ a, ∀ b, Q.cost n S x a + Q.rest U n S x a ≤ Q.cost n S x b + Q.rest U n S x b := fun n S x => by
    obtain ⟨a, -, h⟩ := exists_min_image univ (fun a => Q.cost n S x a + Q.rest U n S x a) univ_nonempty
    exact ⟨a, fun b => h b (mem_univ b)⟩
  choose α h using this
  exact ⟨α, h⟩

/-- `bayes` is the loss of the Bayes-optimal agent: some agent on the record has it, and none has less. -/
theorem bayes_met (n S x) : (∃ π, Q.loss π n S [] x = Q.bayes n S x) ∧ ∀ π, Q.bayes n S x ≤ Q.loss π n S [] x := by
  obtain ⟨α, h⟩ := by_exists Q Q.bayes
  exact ⟨⟨_, (pays_start (bayes_pays h) n S x).antisymm (below_all bayes_below _ n S [] x)⟩, fun π => below_all bayes_below π n S [] x⟩

/-! ### A `U` that gives a factor is the loss, up to that factor -/

lemma below_bayes (h : Q.Below U) (n S x) : U n S x ≤ Q.bayes n S x := by obtain ⟨π, h1⟩ := (bayes_met (Q := Q) n S x).1; exact h1 ▸ below_all h π n S [] x

lemma bayes_pays_le (h : Q.Pays U α) (n S x) : Q.bayes n S x ≤ U n S x := ((bayes_met n S x).2 _).trans (pays_start h n S x)

/-- **The loss in disguise.** If no act costs less than `c₀` for each unit of `U` it takes off, and those of some agent cost at most `c₁`, then the agent is within `c₁ / c₀` of Bayes, and `U` is the Bayes-optimal loss within the same factor, at EVERY doubt and place. -/
theorem disguise {c₀ c₁ : ℝ} (h0 : Q.Below fun n S x => c₀ * U n S x) (h1 : Q.Pays (fun n S x => c₁ * U n S x) α) (n S x) : c₀ * U n S x ≤ Q.bayes n S x ∧ Q.bayes n S x ≤ c₁ * U n S x := ⟨below_bayes h0 n S x, bayes_pays_le h1 n S x⟩

/-! ### Too much is safe, too little is not -/

/-- **Act by a `U` that some agent does pay for, and you lose no more than `U`**; no more even than any one act's price and what it leaves of `U`. -/
theorem safe (hU : Q.Pays U β) (h : Q.By U α) (n S x a) : Q.loss (Q.agent S α) (n + 1) S [] x ≤ Q.cost n S x a + Q.rest U n S x a := by
  have h1 : Q.Pays (fun n S x => match n with | 0 => U 0 S x | n + 1 => Q.cost n S x (α n S x) + Q.rest U n S x (α n S x)) α :=
    ⟨hU.1, fun n S x => add_le_add_right (rest_mono fun r => by
      cases n with
      | zero => exact le_rfl
      | succ n => exact (h n _ _ (β n _ _)).trans (hU.2 n _ _)) _⟩
  exact (pays_start h1 (n + 1) S x).trans (h n S x a)

/-- So the Bayes loss `κ ≥ 1` times too large costs a factor `κ` at most. -/
theorem too_high {κ : ℝ} (hκ : 1 ≤ κ) (h : Q.By (fun n S x => κ * Q.bayes n S x) α) (n S x) : Q.loss (Q.agent S α) n S [] x ≤ κ * Q.bayes n S x := by
  refine pays_start (U := fun n S x => κ * Q.bayes n S x) ⟨fun _ _ => by simp [bayes], fun n S x => ?_⟩ n S x
  obtain ⟨a, -, ha⟩ := exists_mem_eq_inf' (univ_nonempty (α := A)) fun a => Q.cost n S x a + Q.rest Q.bayes n S x a
  refine (h n S x a).trans ?_
  change _ ≤ κ * Q.bayes (n + 1) S x
  rw [bayes_succ, ha, rest_mul, mul_add]
  exact add_le_add_left (le_mul_of_one_le_left (cost_nonneg _ _ _ _) hκ) _

/-! ### A plan that reads no answer -/

lemma held_succ (n S x) : Q.held (n + 1) S x = univ.inf' univ_nonempty fun a => Q.cost n S x a + Q.held n S (Q.G.next x a) := rfl

lemma held_nonneg : ∀ n S x, 0 ≤ Q.held n S x
  | 0, _, _ => le_rfl
  | n + 1, S, x => le_inf' _ _ fun a _ => add_nonneg (cost_nonneg _ _ _ _) (held_nonneg n _ _)

/-- An answer never makes a held plan worse, however the doubt is cut by it. -/
lemma held_cut {ι : Type*} (I : Finset ι) (P : ι → Finset Θ) (hP : ∀ f : Θ → ℝ, ∑ i ∈ I, ∑ θ ∈ P i, f θ = ∑ θ ∈ S, f θ) : ∀ n x, ∑ i ∈ I, Q.held n (P i) x ≤ Q.held n S x
  | 0, x => by simp [held]
  | n + 1, x => by
    rw [held_succ]
    refine le_inf' _ _ fun a _ => (sum_le_sum fun i _ => (inf'_le _ (mem_univ a) : Q.held (n + 1) (P i) x ≤ _)).trans ?_
    rw [sum_add_distrib]
    exact add_le_add (hP _).le (held_cut I P hP n _)

/-- What the answer of act `a` saves who holds the plan made after it. -/
noncomputable def saves (Q : Doubt X A k Θ) (n : ℕ) (S : Finset Θ) (x : X) (a : A) : ℝ := Q.held n S (Q.G.next x a) - Q.rest Q.held n S x a

lemma saves_nonneg (n S x a) : 0 ≤ Q.saves n S x a := sub_nonneg.2 (held_cut _ _ (sum_cut S x a) n _)

lemma held_pays : ∃ β, Q.Pays Q.held β := by
  have : ∀ n S x, ∃ a, Q.held (n + 1) S x = Q.cost n S x a + Q.held n S (Q.G.next x a) := fun n S x => by
    obtain ⟨a, -, h⟩ := exists_mem_eq_inf' (univ_nonempty (α := A)) fun a => Q.cost n S x a + Q.held n S (Q.G.next x a); exact ⟨a, h⟩
  choose β h using this
  exact ⟨β, fun _ _ => le_rfl, fun n S x => by have := saves_nonneg (Q := Q) n S x (β n S x); rw [saves] at this; rw [h n S x]; linarith⟩

/-- **The missing claim.** Count for an act what it pays and what a held plan earns AFTER its answer. Who takes the best act by that (`By held`) loses at most any act's price and what a held plan loses after its answer. -/
theorem foresees (h : Q.By Q.held α) (n S x a) : Q.loss (Q.agent S α) (n + 1) S [] x ≤ Q.cost n S x a + Q.rest Q.held n S x a := by
  obtain ⟨β, h1⟩ := held_pays (Q := Q); exact safe h1 h n S x a

lemma foresees_held (h : Q.By Q.held α) (n S x) : Q.loss (Q.agent S α) n S [] x ≤ Q.held n S x := by
  cases n with
  | zero => simp [loss, held, Ground.lost_zero]
  | succ n =>
    rw [held_succ]
    exact le_inf' _ _ fun a _ => (foresees h n S x a).trans (by have := saves_nonneg (Q := Q) n S x a; rw [saves] at this; linarith)

/-- **Near Bayes if no answer saves more than `K` times its price.** Then even who reads no answer is within `1 + K`. -/
theorem held_near {K : ℝ} (hK : 0 ≤ K) (h : ∀ n S x a, Q.saves n S x a ≤ K * Q.cost n S x a) (n S x) : Q.held n S x ≤ (1 + K) * Q.bayes n S x := by
  have h1 : Q.Below fun n S x => (1 + K)⁻¹ * Q.held n S x := ⟨fun _ _ => by simp [held], fun n S x a => by
    have h2 : Q.held (n + 1) S x ≤ Q.cost n S x a + Q.held n S (Q.G.next x a) := inf'_le _ (mem_univ a)
    have h3 := h n S x a
    rw [saves] at h3
    rw [rest_mul, inv_mul_le_iff₀ (by linarith), mul_add, mul_inv_cancel_left₀ (by linarith)]
    linarith⟩
  have := below_bayes h1 n S x
  rwa [inv_mul_le_iff₀ (by linarith)] at this

lemma held_one (n) (θ) : ∀ x, Q.held n {θ} x = 0 := by
  induction n with
  | zero => intro x; rfl
  | succ n ih =>
    intro x
    refine le_antisymm ?_ (held_nonneg _ _ _)
    obtain ⟨a, -, h⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) fun a => Q.G.pay (Q.W θ) x a + Q.G.told (Q.W θ) n (Q.G.next x a)
    refine (inf'_le _ (mem_univ a) : Q.held (n + 1) {θ} x ≤ _).trans (le_of_eq ?_)
    rw [ih, cost, sum_singleton, Ground.gap, Ground.told, h, sub_self, mul_zero, add_zero]

/-- An answer that tells the worlds apart leaves nothing. -/
lemma rest_tells {n x a} (h : ∀ θ ∈ S, ∀ θ' ∈ S, Q.G.pay (Q.W θ) x a = Q.G.pay (Q.W θ') x a → θ = θ') (hU : ∀ θ x, U n {θ} x = 0) : Q.rest U n S x a = 0 := by
  refine sum_eq_zero fun r hr => ?_
  obtain ⟨θ, hθ, rfl⟩ := mem_image.1 hr
  rw [show Q.cut S x a (Q.G.pay (Q.W θ) x a) = {θ} by
    ext θ'; simp only [cut, mem_filter, mem_singleton]
    exact ⟨fun h1 => h θ' h1.1 θ hθ h1.2, by rintro rfl; exact ⟨hθ, rfl⟩⟩, hU]

/-- One that pays the same in all leaves the doubt as it was. -/
lemma rest_same {n x a} {r : ℝ} (h : ∀ θ ∈ S, Q.G.pay (Q.W θ) x a = r) (hU : ∀ x, U n ∅ x = 0) : Q.rest U n S x a = U n S (Q.G.next x a) := by
  rcases S.eq_empty_or_nonempty with rfl | hS
  · rw [rest, image_empty, sum_empty, hU]
  · rw [rest, show S.image (fun θ => Q.G.pay (Q.W θ) x a) = {r} by
      ext s; simp only [mem_image, mem_singleton]
      exact ⟨fun ⟨θ, hθ, e⟩ => e ▸ h θ hθ, fun e => hS.imp fun θ hθ => ⟨hθ, e ▸ h θ hθ⟩⟩, sum_singleton, cut, filter_true_of_mem h]
end Doubt
open Doubt

section Tools
variable {Q : Doubt X A k Θ} {U : ℕ → Finset Θ → X → ℝ} {S : Finset Θ}

/-- `rest` over any list of pays that has all of them. -/
lemma rest_over {n x a} {I : Finset ℝ} (h : ∀ θ ∈ S, Q.G.pay (Q.W θ) x a ∈ I) (hU : ∀ x, U n ∅ x = 0) : Q.rest U n S x a = ∑ r ∈ I, U n (Q.cut S x a r) (Q.G.next x a) := by
  refine sum_subset (fun r hr => ?_) fun r _ hr => ?_
  · obtain ⟨θ, hθ, rfl⟩ := mem_image.1 hr; exact h θ hθ
  · rw [show Q.cut S x a r = ∅ from filter_eq_empty_iff.2 fun θ hθ e => hr (mem_image.2 ⟨θ, hθ, e⟩), hU]

lemma bayes_nonneg (n) (S : Finset Θ) (x) : 0 ≤ Q.bayes n S x := by
  obtain ⟨π, h⟩ := (bayes_met (Q := Q) n S x).1
  exact h ▸ sum_nonneg fun θ _ => mul_nonneg (Q.nn θ) (Ground.lost_nonneg _ _ _ _)

lemma bayes_held (n) (S : Finset Θ) (x) : Q.bayes n S x ≤ Q.held n S x := by obtain ⟨β, h⟩ := held_pays (Q := Q); exact bayes_pays_le h n S x

lemma bayes_one (n θ x) : Q.bayes n {θ} x = 0 := le_antisymm ((bayes_held n _ x).trans (held_one n θ x).le) (bayes_nonneg _ _ _)
end Tools

/-! ### One unknown act beside a known one -/

section Arm
variable {ρ v : Θ → ℝ} {nn : ∀ θ, 0 ≤ ρ θ} {b : ℝ} {α : ℕ → Finset Θ → Unit → Bool} {S : Finset Θ}

/-- `BayesFactor.arm` under a prior. -/
def armed (ρ v : Θ → ℝ) (nn : ∀ θ, 0 ≤ ρ θ) (b : ℝ) : Doubt Unit Bool Unit Θ := ⟨arm b, fun θ _ => v θ, ρ, nn⟩

/-- One try, one miss. -/
def tryOnce (ρ v : Θ → ℝ) (b : ℝ) (S : Finset Θ) : ℝ := ∑ θ ∈ S, ρ θ * max (b - v θ) 0
def miss (ρ v : Θ → ℝ) (b : ℝ) (S : Finset Θ) : ℝ := ∑ θ ∈ S, ρ θ * max (v θ - b) 0

lemma armed_try (n S) : (armed ρ v nn b).cost n S () true = tryOnce ρ v b S := sum_congr rfl fun θ _ => by simp only [armed, arm_gap]; rfl
lemma armed_miss (n S) : (armed ρ v nn b).cost n S () false = miss ρ v b S := sum_congr rfl fun θ _ => by simp only [armed, arm_gap]; rfl

/-- The least of one try and all misses to come: a function of doubt and time. -/
def armU (ρ v : Θ → ℝ) (b : ℝ) (n : ℕ) (S : Finset Θ) (_ : Unit) : ℝ := min (tryOnce ρ v b S) (n * miss ρ v b S)

include nn in
lemma armU_one (n θ x) : armU ρ v b n {θ} x = 0 := by
  have := nn θ
  simp only [armU, tryOnce, miss, sum_singleton]
  rcases le_total b (v θ) with h | h
  · rw [max_eq_right (by linarith : b - v θ ≤ 0), mul_zero]; exact min_eq_left (by positivity)
  · rw [max_eq_right (by linarith : v θ - b ≤ 0), mul_zero, mul_zero]; exact min_eq_right (by positivity)

lemma rest_try (hv : Function.Injective v) {U : ℕ → Finset Θ → Unit → ℝ} {n} (hU : ∀ θ x, U n {θ} x = 0) : (armed ρ v nn b).rest U n S () true = 0 :=
  rest_tells (fun θ _ θ' _ h => hv (by simpa [armed, arm_pay] using h)) hU

lemma rest_miss {U : ℕ → Finset Θ → Unit → ℝ} {n} (hU : ∀ x, U n ∅ x = 0) : (armed ρ v nn b).rest U n S () false = U n S () :=
  rest_same (r := b) (fun θ _ => by simp [armed, arm_pay]) hU

lemma armU_none (n x) : armU ρ v b n ∅ x = 0 := by simp [armU, tryOnce, miss]

include nn in
lemma try_nn (S) : 0 ≤ tryOnce ρ v b S := sum_nonneg fun θ _ => mul_nonneg (nn θ) (le_max_right _ _)
include nn in
lemma miss_nn (S) : 0 ≤ miss ρ v b S := sum_nonneg fun θ _ => mul_nonneg (nn θ) (le_max_right _ _)

lemma arm_below (hv : Function.Injective v) : (armed ρ v nn b).Below (armU ρ v b) := ⟨fun S _ => by simp [armU], fun n S x a => by
  cases x; cases a
  · rw [armed_miss, rest_miss (armU_none n), armU, armU]; push_cast
    have := miss_nn (nn := nn) (v := v) (b := b) S
    rcases min_choice (tryOnce ρ v b S) (n * miss ρ v b S) with h | h <;> rw [h]
    · exact (min_le_left _ _).trans (by linarith)
    · exact (min_le_right _ _).trans (by linarith)
  · rw [armed_try, rest_try hv (armU_one (nn := nn) n), add_zero]; exact min_le_left _ _⟩

lemma arm_held (n) (S : Finset Θ) (x) : (armed ρ v nn b).held n S x = n * min (tryOnce ρ v b S) (miss ρ v b S) := by
  induction n generalizing x with
  | zero => simp [held]
  | succ n ih =>
    rw [held_succ]; simp only [ih]
    have h1 : ∀ a, (armed ρ v nn b).cost n S x a = if a then tryOnce ρ v b S else miss ρ v b S := fun a => by cases x; cases a <;> simp [armed_try, armed_miss]
    simp only [h1]
    refine le_antisymm ?_ (le_inf' _ _ fun a _ => ?_)
    · push_cast
      rcases min_choice (tryOnce ρ v b S) (miss ρ v b S) with h | h
      · exact (inf'_le _ (mem_univ true)).trans (le_of_eq (by simp only [h]; simp; ring))
      · exact (inf'_le _ (mem_univ false)).trans (le_of_eq (by simp only [h]; simp; ring))
    · push_cast; cases a <;> simp <;> linarith [min_le_left (tryOnce ρ v b S) (miss ρ v b S), min_le_right (tryOnce ρ v b S) (miss ρ v b S)]

/-- **One arm.** Who counts what a held plan earns after the answer is Bayes-optimal, for any prior and any `b`, with no doubt fitted by hand: it tries just if one try costs less than all misses to come. -/
theorem arm_right (hv : Function.Injective v) (h : (armed ρ v nn b).By (armed ρ v nn b).held α) (n S) :
    (armed ρ v nn b).loss ((armed ρ v nn b).agent S α) n S [] () = armU ρ v b n S () ∧ ∀ π, armU ρ v b n S () ≤ (armed ρ v nn b).loss π n S [] () := by
  refine ⟨(pays_start (U := armU ρ v b) ⟨fun S _ => by simp [armU, try_nn (nn := nn) S], fun n S x => ?_⟩ n S ()).antisymm (below_all (arm_below hv) _ n S [] ()), fun π => below_all (arm_below hv) π n S [] ()⟩
  cases x
  have ht := try_nn (nn := nn) (v := v) (b := b) S
  have hm := miss_nn (nn := nn) (v := v) (b := b) S
  have hz : ∀ x, (armed ρ v nn b).held n ∅ x = 0 := fun x => by rw [arm_held]; simp [tryOnce, miss]
  have h1 := h n S () true
  have h2 := h n S () false
  rw [armed_try, rest_try hv (held_one n)] at h1
  rw [armed_miss, rest_miss hz, arm_held] at h2
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  cases hα : α n S ()
  · rw [hα, armed_miss, rest_miss hz, arm_held] at h1
    rw [armed_miss, rest_miss (armU_none n), armU, armU]; push_cast
    have h3 : miss ρ v b S ≤ tryOnce ρ v b S := by have := mul_nonneg hn (le_min ht hm); linarith
    rw [min_eq_right h3] at h1
    rw [min_eq_right (a := tryOnce ρ v b S) (b := n * miss ρ v b S) (by linarith)]
    exact le_min (by linarith) (by linarith)
  · rw [hα, armed_try, rest_try hv (held_one n)] at h2
    rw [armed_try, rest_try hv (armU_one (nn := nn) n), armU]; push_cast
    refine le_min (by linarith) ?_
    have := mul_le_mul_of_nonneg_left (min_le_right (tryOnce ρ v b S) (miss ρ v b S)) hn
    linarith

/-- **Half the loss itself is no good.** Act by exactly half of the Bayes-optimal loss, with a miss under half a try: never a try, a miss each time, `n miss` for ever, where one try is enough. -/
theorem half (hv : Function.Injective v) (h : (armed ρ v nn b).By (fun n S x => 1 / 2 * (armed ρ v nn b).bayes n S x) α) (hS : 2 * miss ρ v b S < tryOnce ρ v b S) (n) :
    (armed ρ v nn b).loss ((armed ρ v nn b).agent S α) n S [] () = n * miss ρ v b S ∧ (armed ρ v nn b).bayes n S () ≤ tryOnce ρ v b S := by
  have hb : ∀ n S, (armed ρ v nn b).bayes n S () ≤ tryOnce ρ v b S := fun n S => by
    cases n with
    | zero => exact try_nn (nn := nn) S
    | succ n =>
      rw [bayes_succ]; refine (inf'_le _ (mem_univ true)).trans ?_
      simp only [armed_try, rest_try hv (bayes_one n), add_zero]; exact le_rfl
  have never : ∀ n, α n S () = false := fun n => by
    by_contra h1
    have h2 := h n S () false
    rw [Bool.eq_true_of_not_eq_false h1, armed_try, armed_miss, rest_try hv (fun θ x => by rw [bayes_one, mul_zero]), rest_miss (fun x => by
      rw [show (armed ρ v nn b).bayes n ∅ x = 0 from le_antisymm ((hb n ∅).trans (by simp [tryOnce])) (bayes_nonneg _ _ _), mul_zero])] at h2
    have := hb n S; linarith
  have key : ∀ n R, (armed ρ v nn b).seen S R = S → (armed ρ v nn b).loss ((armed ρ v nn b).agent S α) n S R () = n * miss ρ v b S := by
    intro n
    induction n with
    | zero => intro R _; simp [loss, Ground.lost_zero]
    | succ n ih =>
      intro R hR
      have h1 : (armed ρ v nn b).agent S α n (R, ()) = false := by rw [agent, hR]; exact never n
      have h2 : ∀ θ ∈ S, (armed ρ v nn b).G.pay ((armed ρ v nn b).W θ) () false = b := fun θ _ => by simp [armed, arm_pay]
      rw [loss_succ, h1, armed_miss]
      rcases S.eq_empty_or_nonempty with rfl | hne
      · simp [miss, tryOnce] at hS
      · rw [show S.image (fun θ => (armed ρ v nn b).G.pay ((armed ρ v nn b).W θ) () false) = {b} by
          ext s; simp only [mem_image, mem_singleton]
          exact ⟨fun ⟨θ, hθ, e⟩ => e ▸ h2 θ hθ, fun e => hne.imp fun θ hθ => ⟨hθ, e ▸ h2 θ hθ⟩⟩, sum_singleton,
          show (armed ρ v nn b).cut S () false b = S from filter_true_of_mem h2, ih _ (by rw [seen_cons, hR]; exact filter_true_of_mem h2)]
        push_cast; ring
  exact ⟨key n [] seen_nil, hb n S⟩
end Arm

/-! ### Doors -/

section Doors
variable [Fintype Θ] [Nonempty Θ] {α : ℕ → Finset Θ → Unit → Θ}

/-- One of the doors pays 1 each time, the others nothing. -/
def doors (Θ : Type*) [DecidableEq Θ] [Fintype Θ] : Doubt Unit Θ Θ Θ := ⟨⟨fun _ _ => 0, fun _ a i => if i = a then 1 else 0, fun _ _ => ()⟩, fun θ i => if i = θ then 1 else 0, fun _ => 1, fun _ => zero_le_one⟩

lemma doors_pay (θ a : Θ) : (doors Θ).G.pay ((doors Θ).W θ) () a = if a = θ then 1 else 0 := by simp [Ground.pay, doors, dotProduct, eq_comm]

lemma doors_gap (n) (θ a : Θ) : (doors Θ).G.gap ((doors Θ).W θ) n () a = 1 - if a = θ then 1 else 0 := by
  have hn : ∀ x a, (doors Θ).G.next x a = id x := fun _ _ => rfl
  refine le_antisymm (Ground.road_le hn _ n () a fun c => ?_) ?_
  · rw [doors_pay, doors_pay]; split_ifs <;> norm_num
  · refine le_trans (le_of_eq ?_) (Ground.road_ge hn _ n () a θ); rw [doors_pay, doors_pay, ite_eq_left rfl]

lemma doors_cost (n) (S : Finset Θ) (a) : (doors Θ).cost n S () a = #S - if a ∈ S then 1 else 0 := by
  rw [cost, sum_congr rfl fun θ _ => by rw [doors_gap, show (doors Θ).ρ θ = 1 from rfl, one_mul]]
  simp [sum_sub_distrib]

lemma doors_rest {U : ℕ → Finset Θ → Unit → ℝ} {n} (hU : ∀ x, U n ∅ x = 0) (h1 : ∀ θ x, U n {θ} x = 0) (S a) : (doors Θ).rest U n S () a = U n (S.erase a) () := by
  rw [rest_over (I := {0, 1}) (fun θ _ => by rw [doors_pay]; split_ifs <;> simp) hU, sum_pair zero_ne_one]
  have e0 : (doors Θ).cut S () a 0 = S.erase a := by
    ext θ; simp only [cut, mem_filter, doors_pay, mem_erase]; by_cases h : a = θ <;> simp [h, eq_comm]
  have e1 : (doors Θ).cut S () a 1 = ∅ ∨ (doors Θ).cut S () a 1 = {a} := by
    by_cases h : a ∈ S
    · right; ext θ; simp only [cut, mem_filter, doors_pay, mem_singleton]; by_cases h2 : a = θ
      · subst h2; simp [h]
      · simp [h2, Ne.symm h2]
    · left; refine filter_eq_empty_iff.2 fun θ hθ => ?_
      rw [doors_pay, ite_eq_right (by rintro rfl; exact h hθ)]; exact zero_ne_one
  rw [e0]; rcases e1 with e | e <;> rw [e]
  · rw [hU, add_zero]
  · rw [h1, add_zero]

/-- With `m` doors left and `n` acts: `(m - 1) + (m - 2) + …`, `n` terms. A function of how MANY doors are left. -/
def doorsU (n : ℕ) (S : Finset Θ) (_ : Unit) : ℝ := ∑ j ∈ range n, ((#S - 1 - j : ℕ) : ℝ)

omit [Fintype Θ] [Nonempty Θ] in
lemma doorsU_low {S : Finset Θ} (h : #S ≤ 1) (n x) : doorsU n S x = 0 := sum_eq_zero fun j _ => by rw [show #S - 1 - j = 0 by omega, Nat.cast_zero]

omit [Fintype Θ] [Nonempty Θ] in
lemma doorsU_succ {S : Finset Θ} {a} (h : a ∈ S) (n x) : doorsU (n + 1) S x = #S - 1 + doorsU n (S.erase a) x := by
  have h1 : 1 ≤ #S := card_pos.2 ⟨a, h⟩
  rw [doorsU, sum_range_succ', doorsU, card_erase_of_mem h, add_comm]
  congr 1
  · simp [Nat.cast_sub h1]
  · exact sum_congr rfl fun j _ => by congr 1; omega

lemma doors_below : (doors Θ).Below doorsU := ⟨fun _ _ => by simp [doorsU], fun n S x a => by
  cases x
  rw [doors_cost, doors_rest (fun x => doorsU_low (by simp) n x) (fun θ x => doorsU_low (by simp) n x)]
  by_cases h : a ∈ S
  · rw [doorsU_succ h, ite_eq_left h]
  · rw [erase_eq_of_notMem h, ite_eq_right h, doorsU, sum_range_succ, ← doorsU.eq_1 n S (), sub_zero, add_comm]
    exact add_le_add_left (by exact_mod_cast (by omega : #S - 1 - n ≤ #S)) _⟩

lemma doors_held (n) (S : Finset Θ) (x) : (doors Θ).held n S x = n * ((#S - 1 : ℕ) : ℝ) := by
  induction n generalizing x with
  | zero => simp [held]
  | succ n ih =>
    cases x
    rw [held_succ]; simp only [ih]; push_cast
    rcases S.eq_empty_or_nonempty with rfl | ⟨a, ha⟩
    · simp only [doors_cost]; simp
    · have h1 : 1 ≤ #S := card_pos.2 ⟨a, ha⟩
      refine le_antisymm ((inf'_le _ (mem_univ a)).trans (le_of_eq ?_)) (le_inf' _ _ fun c _ => ?_)
      · rw [doors_cost, ite_eq_left ha, Nat.cast_sub h1]; push_cast; ring
      · rw [doors_cost, Nat.cast_sub h1]; push_cast; split_ifs <;> linarith

/-- **Doors.** The same agent is Bayes-optimal here too. What a held plan loses, `n (m - 1)`, grows with the length, and the loss doesn't: so `held` is no measure of the loss, and still good to act by. -/
theorem doors_right (h : (doors Θ).By (doors Θ).held α) (n S) :
    (doors Θ).loss ((doors Θ).agent S α) n S [] () = doorsU n S () ∧ (∀ π, doorsU n S () ≤ (doors Θ).loss π n S [] ()) ∧ (doors Θ).held n S () = n * ((#S - 1 : ℕ) : ℝ) := by
  refine ⟨(pays_start (U := doorsU) ⟨fun _ _ => by simp [doorsU], fun n S x => ?_⟩ n S ()).antisymm (below_all doors_below _ n S [] ()), fun π => below_all doors_below π n S [] (), doors_held n S ()⟩
  cases x
  have hz : ∀ x, (doors Θ).held n ∅ x = 0 := fun x => by rw [doors_held]; simp
  rw [doors_cost, doors_rest (fun x => doorsU_low (by simp) n x) (fun θ x => doorsU_low (by simp) n x)]
  rcases S.eq_empty_or_nonempty with rfl | ⟨c, hc⟩
  · simp [doorsU]
  have h1 : α n S () ∈ S := by
    by_contra h1
    have h2 := h n S () c
    rw [doors_cost, doors_cost, doors_rest hz (held_one n), doors_rest hz (held_one n), doors_held, doors_held, ite_eq_right h1, ite_eq_left hc, erase_eq_of_notMem h1] at h2
    have h3 : (n : ℝ) * ((#(S.erase c) - 1 : ℕ) : ℝ) ≤ n * ((#S - 1 : ℕ) : ℝ) := mul_le_mul_of_nonneg_left (by exact_mod_cast Nat.sub_le_sub_right (card_erase_le) 1) (Nat.cast_nonneg n)
    linarith
  rw [doorsU_succ h1, ite_eq_left h1]
end Doors
/-! ### One's own loss to come -/

section Own
variable {Q : Doubt X A k Θ} {α β : ℕ → Finset Θ → X → A}

/-- What `α` itself will lose. -/
noncomputable def own (Q : Doubt X A k Θ) (α : ℕ → Finset Θ → X → A) : ℕ → Finset Θ → X → ℝ
  | 0, _, _ => 0
  | n + 1, S, x => Q.cost n S x (α n S x) + Q.rest (fun _ => own Q α n) n S x (α n S x)

lemma own_pays : Q.Pays (own Q α) α := ⟨fun _ _ => le_rfl, fun _ _ _ => le_rfl⟩

lemma own_le (n) (S : Finset Θ) (x) : Q.bayes n S x ≤ own Q α n S x := bayes_pays_le own_pays n S x

/-- It is what `α` loses. -/
lemma own_eq (S₀ : Finset Θ) : ∀ n R x, Q.loss (Q.agent S₀ α) n (Q.seen S₀ R) R x = own Q α n (Q.seen S₀ R) x
  | 0, R, x => by simp [loss, Ground.lost_zero, own]
  | n + 1, R, x => by
    rw [loss_succ, show Q.agent S₀ α n (R, x) = α n (Q.seen S₀ R) x from rfl, own, rest]
    refine congrArg _ (sum_congr rfl fun r _ => ?_)
    have := own_eq S₀ n (⟨x, α n (Q.seen S₀ R) x, r, Q.G.next x (α n (Q.seen S₀ R) x)⟩ :: R) (Q.G.next x (α n (Q.seen S₀ R) x))
    rwa [seen_cons] at this

lemma own_start (n) (S : Finset Θ) (x) : Q.loss (Q.agent S α) n S [] x = own Q α n S x := by simpa only [seen_nil] using own_eq (Q := Q) (α := α) S n [] x

/-- **Within `κ` of Bayes if no act betters its own loss to come by more than `κ` times the act's price.** -/
theorem own_near {κ : ℝ} (hκ : 0 < κ) (h : ∀ n S x a, own Q α (n + 1) S x ≤ κ * Q.cost n S x a + Q.rest (own Q α) n S x a) (n) (S : Finset Θ) (x) : own Q α n S x ≤ κ * Q.bayes n S x := by
  have h1 : Q.Below fun n S x => κ⁻¹ * own Q α n S x := ⟨fun _ _ => by simp [own], fun n S x a => by
    rw [rest_mul, inv_mul_le_iff₀ hκ, mul_add, mul_inv_cancel_left₀ hκ.ne']; exact h n S x a⟩
  have := below_bayes h1 n S x
  rwa [inv_mul_le_iff₀ hκ] at this

/-- **Who acts best by its OWN loss to come is Bayes-optimal.** -/
theorem own_best (h : Q.By (own Q α) α) (n) (S : Finset Θ) (x) : own Q α n S x = Q.bayes n S x :=
  le_antisymm (by simpa using own_near (κ := 1) one_pos (fun n S x a => by rw [one_mul]; exact h n S x a) n S x) (own_le n S x)
end Own

/-! ### A question before an unknown act that comes back -/

section Question
variable {lam η : ℝ} {n : ℕ}

def sgn (θ : Bool) : ℝ := if θ then 1 else -1

/-- At `false` one may ask, at price `lam`, for the one sign; then at `true`, for good, an act pays it and another pays 0. -/
def question (lam η : ℝ) : Doubt Bool Bool Unit Bool := ⟨⟨fun x a => if x = false ∧ a = true then -lam else 0, fun x a _ => if a then (if x then 1 else η) else 0, fun _ _ => true⟩, fun θ _ => sgn θ, fun _ => 1, fun _ => zero_le_one⟩

lemma q_pay (θ x a) : (question lam η).G.pay ((question lam η).W θ) x a = if a then (if x then sgn θ else -lam + η * sgn θ) else 0 := by
  cases x <;> cases a <;> simp [question, Ground.pay, dotProduct]

lemma q_road : ∀ x a, (question lam η).G.next x a = (fun _ => true) x := fun _ _ => rfl

lemma q_gap (h0 : 0 < η) (h1 : η ≤ lam) (n θ x a) : (question lam η).G.gap ((question lam η).W θ) n x a =
    if x then (if a = θ then 0 else 1) else (if a then lam - η * sgn θ else 0) := by
  refine le_antisymm (Ground.road_le q_road _ n x a fun c => ?_) ?_
  · rw [q_pay, q_pay]; cases x <;> cases a <;> cases c <;> cases θ <;> simp [sgn] <;> linarith
  · cases x
    · refine le_trans (le_of_eq ?_) (Ground.road_ge q_road _ n _ a false); rw [q_pay, q_pay]; cases a <;> simp; ring
    · refine le_trans (le_of_eq ?_) (Ground.road_ge q_road _ n _ a θ); rw [q_pay, q_pay]; cases a <;> cases θ <;> simp [sgn]

lemma q_cost (h0 : 0 < η) (h1 : η ≤ lam) (n x a) : (question lam η).cost n univ x a = if x then 1 else (if a then 2 * lam else 0) := by
  simp only [cost, q_gap h0 h1, Fintype.sum_bool, show ∀ θ, (question lam η).ρ θ = 1 from fun _ => rfl]
  cases x <;> cases a <;> simp [sgn]; ring

lemma q_tells (h0 : 0 < η) {U : ℕ → Finset Bool → Bool → ℝ} (hU : ∀ θ x, U n {θ} x = 0) (S x) : (question lam η).rest U n S x true = 0 :=
  rest_tells (fun θ _ θ' _ h => by rw [q_pay, q_pay] at h; cases x <;> cases θ <;> cases θ' <;> simp [sgn] at h ⊢ <;> linarith) hU

lemma q_silent {U : ℕ → Finset Bool → Bool → ℝ} (hU : ∀ x, U n ∅ x = 0) (S x) : (question lam η).rest U n S x false = U n S true :=
  rest_same (r := 0) (fun θ _ => by rw [q_pay]; simp) hU

lemma bayes_none {Q : Doubt X A k Θ} (n x) : Q.bayes n ∅ x = 0 := le_antisymm (by have := (bayes_met (Q := Q) n ∅ x).2 fun _ _ => Classical.arbitrary A; simpa [loss] using this) (bayes_nonneg _ _ _)

lemma held_none {Q : Doubt X A k Θ} (n x) : Q.held n ∅ x = 0 := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => rw [held_succ]; simp only [ih, cost, sum_empty, add_zero]; exact inf'_const _ _

lemma inf_bool (f : Bool → ℝ) : univ.inf' univ_nonempty f = min (f true) (f false) := by
  refine le_antisymm (le_min (inf'_le _ (mem_univ _)) (inf'_le _ (mem_univ _))) (le_inf' _ _ fun a _ => ?_)
  cases a; exacts [min_le_right _ _, min_le_left _ _]

/-- **Right:** ask just if that is dearer than neither one try later nor all misses, here one try. **Wrong:** who counts what a HELD plan loses after not asking counts a miss each time, `n + 1` of them, though it would try once itself. So it asks at any price under half of that. -/
theorem overpays (h0 : 0 < η) (h1 : η ≤ lam) (n) :
    (question lam η).bayes (n + 2) univ false = min (2 * lam) 1 ∧
    ∀ α, (question lam η).By (question lam η).held α → (2 * lam < n + 1 → (question lam η).loss ((question lam η).agent univ α) (n + 2) univ [] false = 2 * lam) := by
  have b1 : ∀ n, (question lam η).bayes (n + 1) univ true = 1 := fun n => by
    rw [bayes_succ, inf_bool, q_tells h0 (bayes_one n), q_silent (bayes_none n), q_cost h0 h1, q_cost h0 h1]
    simpa using bayes_nonneg _ _ _
  have k1 : ∀ n, (question lam η).held n univ true = n := fun n => by
    induction n with
    | zero => simp [held]
    | succ n ih => rw [held_succ, inf_bool, q_cost h0 h1, q_cost h0 h1, q_road, q_road, ih]; simp; ring
  refine ⟨?_, fun α h h2 => ?_⟩
  · rw [bayes_succ, inf_bool, q_tells h0 (bayes_one _), q_silent (bayes_none _), q_cost h0 h1, q_cost h0 h1, b1]; simp
  · have h3 : α (n + 1) univ false = true := by
      by_contra h3
      have h4 := h (n + 1) univ false true
      rw [Bool.eq_false_of_not_eq_true h3, q_tells h0 (held_one _), q_silent (held_none _), q_cost h0 h1, q_cost h0 h1, k1] at h4
      push_cast at h4; simp at h4; linarith
    rw [own_start, own, h3, q_cost h0 h1]
    have h6 : (question lam η).rest (fun _ => own (question lam η) α (n + 1)) (n + 1) univ false true = 0 := q_tells h0 (fun θ x => by
      have h8 := foresees_held (S := {θ}) h (n + 1) x
      rw [held_one, own_start] at h8
      exact le_antisymm h8 ((bayes_nonneg _ _ _).trans (own_le _ _ _))) univ false
    rw [h6]; simp
end Question

/-! ### Two unknown acts, a weight each -/

section Two
variable {p : ℝ} {hp0 : 0 ≤ p} {hp1 : p ≤ 1}

/-- What the two acts pay. The first: 1, or -1 with chance `p`. The second: 1 or -3, evenly. -/
def twoW (θ : Bool × Bool) (a : Bool) : ℝ := if a then (if θ.1 then 1 else -1) else (if θ.2 then 1 else -3)

/-- The first act is `true`, the second `false`; they are the only ones and come back for ever. -/
noncomputable def two (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : Doubt Unit Bool Bool (Bool × Bool) :=
  ⟨⟨fun _ _ => 0, fun _ a i => if i = a then 1 else 0, fun _ _ => ()⟩, twoW, fun θ => (if θ.1 then 1 - p else p) / 2, fun θ => by split_ifs <;> linarith⟩

lemma two_pay (θ x a) : (two p hp0 hp1).G.pay ((two p hp0 hp1).W θ) x a = twoW θ a := by simp [two, Ground.pay, dotProduct]

lemma two_gap (n θ x a) : (two p hp0 hp1).G.gap ((two p hp0 hp1).W θ) n x a = max (twoW θ (!a) - twoW θ a) 0 := by
  have hn : ∀ x a, (two p hp0 hp1).G.next x a = id x := fun _ _ => rfl
  refine le_antisymm (Ground.road_le hn _ n x a fun c => ?_) (max_le ?_ (Ground.gap_nonneg _ _ _ _))
  · rw [two_pay, two_pay]
    by_cases h : c = a
    · subst h; linarith [le_max_right (twoW θ (!c) - twoW θ c) 0]
    · rw [show c = !a by cases a <;> cases c <;> simp_all]; linarith [le_max_left (twoW θ (!a) - twoW θ a) 0]
  · exact le_trans (le_of_eq (by rw [two_pay, two_pay])) (Ground.road_ge hn _ n x a (!a))

lemma two_cost (n) (S : Finset (Bool × Bool)) (x a) : (two p hp0 hp1).cost n S x a = ∑ θ ∈ S, (if θ.1 then 1 - p else p) / 2 * max (twoW θ (!a) - twoW θ a) 0 := sum_congr rfl fun θ _ => by rw [two_gap]; rfl

/-- What is left once the first act paid `r`, or the second. -/
lemma two_rest {U : ℕ → Finset (Bool × Bool) → Unit → ℝ} {n} (hU : ∀ x, U n ∅ x = 0) (x) :
    (two p hp0 hp1).rest U n univ x true = U n {(true, true), (true, false)} () + U n {(false, true), (false, false)} () ∧
    (two p hp0 hp1).rest U n univ x false = U n {(true, true), (false, true)} () + U n {(true, false), (false, false)} () := by
  constructor
  · rw [rest_over (I := {1, -1}) (fun θ _ => by rw [two_pay]; rcases θ with ⟨s, t⟩; cases s <;> simp [twoW]) hU, sum_pair (by norm_num)]
    congr 1 <;> congr 1 <;> ext ⟨s, t⟩ <;> simp only [cut, mem_filter, two_pay] <;> cases s <;> cases t <;> simp [twoW] <;> norm_num
  · rw [rest_over (I := {1, -3}) (fun θ _ => by rw [two_pay]; rcases θ with ⟨s, t⟩; cases t <;> simp [twoW]) hU, sum_pair (by norm_num)]
    congr 1 <;> congr 1 <;> ext ⟨s, t⟩ <;> simp only [cut, mem_filter, two_pay] <;> cases s <;> cases t <;> simp [twoW] <;> norm_num

lemma two_held (n) (S : Finset (Bool × Bool)) (x) : (two p hp0 hp1).held n S x = n * min ((two p hp0 hp1).cost 0 S () true) ((two p hp0 hp1).cost 0 S () false) := by
  induction n generalizing x with
  | zero => simp [held]
  | succ n ih =>
    cases x
    rw [held_succ, inf_bool, ih, min_add_add_right, two_cost, two_cost, two_cost, two_cost]; push_cast; ring

/-- **Two unknown acts.** The first is nearly sure and settles all, if `p` is small. Who counts by a held plan tries the second first, once the life is longer than `2 / p`, as only its answer would change a held plan. It loses over 1; `2 p` is enough. No factor. -/
theorem two_wrong (n : ℕ) (hn : 2 < (n + 2) * p) (α) (h : (two p hp0 hp1).By (two p hp0 hp1).held α) :
    2 - p ≤ (two p hp0 hp1).loss ((two p hp0 hp1).agent univ α) (n + 1) univ [] () ∧ (two p hp0 hp1).bayes (n + 1) univ () ≤ 2 * p := by
  have c1 : ∀ n, (two p hp0 hp1).cost n univ () true = p := fun n => by rw [two_cost, Fintype.sum_prod_type]; simp [twoW]; norm_num
  have c2 : ∀ n, (two p hp0 hp1).cost n univ () false = 2 - p := fun n => by rw [two_cost, Fintype.sum_prod_type]; simp [twoW]; norm_num; ring
  constructor
  · have h1 : α n univ () = false := by
      by_contra h1
      have h2 := h n univ () false
      rw [Bool.eq_true_of_not_eq_false h1, c1, c2, (two_rest (held_none n) ()).1, (two_rest (held_none n) ()).2] at h2
      simp only [two_held, two_cost] at h2
      rw [sum_pair (by simp), sum_pair (by simp), sum_pair (by simp), sum_pair (by simp), sum_pair (by simp), sum_pair (by simp), sum_pair (by simp), sum_pair (by simp)] at h2
      norm_num [twoW] at h2
      rw [min_eq_left (by linarith : 0 ≤ (1 - p) / 2 * 4), min_eq_right hp0, min_eq_left (by linarith : 0 ≤ (1 - p) / 2 * 4 + p)] at h2
      linarith
    rw [own_start, own, h1, c2]
    exact le_add_of_nonneg_right (sum_nonneg fun r _ => (bayes_nonneg _ _ _).trans (own_le _ _ _))
  · rw [bayes_succ]
    refine (inf'_le _ (mem_univ true)).trans ?_
    rw [c1, (two_rest (bayes_none n) ()).1]
    have h1 : (two p hp0 hp1).bayes n {(true, true), (true, false)} () ≤ 0 := (bayes_held _ _ _).trans (by
      rw [two_held, two_cost, two_cost, sum_pair (by simp), sum_pair (by simp)]
      norm_num [twoW]; exact mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg n) (min_le_left _ _))
    have h2 : (two p hp0 hp1).bayes n {(false, true), (false, false)} () ≤ p := by
      cases n with
      | zero => exact hp0
      | succ n =>
        rw [bayes_succ]; refine (inf'_le _ (mem_univ false)).trans ?_
        rw [rest_tells (fun θ hθ θ' hθ' e => ?_) (bayes_one n), two_cost, sum_pair (by simp)]
        · norm_num [twoW]
        · rw [two_pay, two_pay] at e; simp only [mem_insert, mem_singleton] at hθ hθ'
          rcases hθ with rfl | rfl <;> rcases hθ' with rfl | rfl <;> first | rfl | (norm_num [twoW] at e)
    linarith
end Two

/-! ### Answers of use only together -/

section Together
variable {lam η L : ℝ}

/-- Two coins, and one more that is the two against each other. -/
def coins (θ : Bool × Bool) (i : Fin 3) : ℝ := if i = 0 then sgn θ.1 else if i = 1 then sgn (xor θ.1 θ.2) else sgn θ.2

/-- Place 0 asks for the first coin, place 1 for the second, each at price `lam`. From place 2 on an act pays the third times `L`, up or down. -/
def clues (lam η L : ℝ) : Doubt ℕ Bool (Fin 3) (Bool × Bool) :=
  ⟨⟨fun x a => if x < 2 ∧ a = true then -lam else 0, fun x a i => if x < 2 then (if a = true ∧ (i : ℕ) = x then η else 0) else if i = 2 then (if a then L else -L) else 0, fun x _ => x + 1⟩, coins, fun _ => 1, fun _ => zero_le_one⟩

lemma cl_pay (θ x a) : (clues lam η L).G.pay ((clues lam η L).W θ) x a =
    if x < 2 then (if a then -lam + η * (if x = 0 then sgn θ.1 else sgn (xor θ.1 θ.2)) else 0) else (if a then L else -L) * sgn θ.2 := by
  rcases x with _ | _ | x <;> cases a <;> simp [clues, Ground.pay, dotProduct, Fin.sum_univ_three, coins]

lemma cl_road : ∀ x a, (clues lam η L).G.next x a = (fun x => x + 1) x := fun _ _ => rfl

lemma cl_gap (h0 : 0 < η) (h1 : η ≤ lam) (hL : 0 ≤ L) (n θ x a) : (clues lam η L).G.gap ((clues lam η L).W θ) n x a =
    if x < 2 then (if a then lam - η * (if x = 0 then sgn θ.1 else sgn (xor θ.1 θ.2)) else 0) else L - (if a then L else -L) * sgn θ.2 := by
  have s1 : ∀ b, sgn b ≤ 1 ∧ -1 ≤ sgn b := fun b => by cases b <;> norm_num [sgn]
  refine le_antisymm (Ground.road_le cl_road _ n x a fun c => ?_) ?_
  · rw [cl_pay, cl_pay]
    by_cases hx : x < 2
    · simp only [hx, ite_true]
      have := s1 θ.1; have := s1 (xor θ.1 θ.2)
      cases a <;> cases c <;> simp <;> split_ifs <;> nlinarith
    · simp only [hx, ite_false]
      cases c <;> cases h : θ.2 <;> simp [sgn] <;> linarith
  · by_cases hx : x < 2
    · refine le_trans (le_of_eq ?_) (Ground.road_ge cl_road _ n x a false)
      rw [cl_pay, cl_pay]; cases a <;> simp [hx]; ring
    · refine le_trans (le_of_eq ?_) (Ground.road_ge cl_road _ n x a θ.2)
      rw [cl_pay, cl_pay]; simp only [hx, ite_false]; cases h : θ.2 <;> simp [sgn]

lemma cl_fork (h0 : 0 < η) (h1 : η ≤ lam) (hL : 0 ≤ L) (n) (S : Finset (Bool × Bool)) (hS : ∑ θ ∈ S, sgn θ.2 = 0) (a) : (clues lam η L).cost n S 2 a = #S * L := by
  simp only [cost, cl_gap h0 h1 hL, show ∀ θ, (clues lam η L).ρ θ = 1 from fun _ => rfl, one_mul, show ¬(2 < 2) by omega, ite_false, sum_sub_distrib, ← mul_sum, hS]
  simp

/-- **Of use only together.** An agent that loses `8 lam` over the four worlds, `2 lam` in the mean, by buying both clues. And whoever acts by ANY `U` that one clue alone doesn't lower buys none and loses `4 L`. `held` is such a `U`. -/
theorem together (h0 : 0 < η) (h1 : η ≤ lam) (hL : 0 ≤ L) :
    (clues lam η L).bayes 3 univ 0 ≤ 8 * lam ∧
    (∀ U α, (∀ x, U 2 ∅ x = 0) → (∀ x, U 1 ∅ x = 0) → U 2 univ 1 ≤ (clues lam η L).rest U 2 univ 0 true → U 1 univ 2 ≤ (clues lam η L).rest U 1 univ 1 true → (clues lam η L).By U α →
      (clues lam η L).loss ((clues lam η L).agent univ α) 3 univ [] 0 = 4 * L) ∧
    (clues lam η L).held 2 univ 1 ≤ (clues lam η L).rest (clues lam η L).held 2 univ 0 true ∧ (clues lam η L).held 1 univ 2 ≤ (clues lam η L).rest (clues lam η L).held 1 univ 1 true := by
  have hl : 0 < lam := h0.trans_le h1
  have ne : -lam + η ≠ -lam - η := by intro h; linarith
  have half : ∀ (U : ℕ → Finset (Bool × Bool) → ℕ → ℝ) n, (∀ x, U n ∅ x = 0) →
      (clues lam η L).rest U n univ 0 true = U n {(true, true), (true, false)} 1 + U n {(false, true), (false, false)} 1 ∧
      (clues lam η L).rest U n univ 1 true = U n {(true, false), (false, true)} 2 + U n {(true, true), (false, false)} 2 := fun U n hU => by
    constructor
    all_goals
      rw [rest_over (I := {-lam + η, -lam - η}) (fun θ _ => by rw [cl_pay]; rcases θ with ⟨s, t⟩; cases s <;> cases t <;> simp [sgn, sub_eq_add_neg]) hU, sum_pair ne]
      congr 1 <;> congr 1 <;> ext ⟨s, t⟩ <;> simp only [cut, mem_filter, cl_pay] <;> cases s <;> cases t <;> simp [sgn, sub_eq_add_neg] <;> intro <;> linarith
  have quiet : ∀ (U : ℕ → Finset (Bool × Bool) → ℕ → ℝ) n x, x < 2 → (∀ x, U n ∅ x = 0) → (clues lam η L).rest U n univ x false = U n univ (x + 1) := fun U n x hx hU =>
    rest_same (r := 0) (fun θ _ => by rw [cl_pay]; simp [hx]) hU
  have pass : ∀ n x S, x < 2 → (clues lam η L).cost n S x false = 0 := fun n x S hx => sum_eq_zero fun θ _ => by rw [cl_gap h0 h1 hL]; simp [hx]
  have asks : ∀ n x, x < 2 → (clues lam η L).cost n univ x true = 4 * lam := fun n x hx => by
    simp only [cost, cl_gap h0 h1 hL, hx, show ∀ θ, (clues lam η L).ρ θ = 1 from fun _ => rfl]
    rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool]
    interval_cases x <;> simp [sgn] <;> ring
  have hu : ∑ θ : Bool × Bool, sgn θ.2 = 0 := by rw [Fintype.sum_prod_type]; simp [sgn]
  have low : ∀ S : Finset (Bool × Bool), ∑ θ ∈ S, sgn θ.2 = 0 → ∀ x, x = 1 ∨ x = 2 → ∀ n, n + x = 3 → (clues lam η L).held n S x ≥ #S * L := by
    have h2 : ∀ S : Finset (Bool × Bool), ∑ θ ∈ S, sgn θ.2 = 0 → (clues lam η L).held 1 S 2 ≥ #S * L := fun S hS => by
      rw [held_succ]; exact le_inf' _ _ fun a _ => by rw [cl_fork h0 h1 hL 0 S hS]; simp [held]
    rintro S hS x (rfl | rfl) n hn
    · obtain rfl : n = 2 := by omega
      rw [held_succ]; exact le_inf' _ _ fun a _ => le_add_of_nonneg_of_le (cost_nonneg _ _ _ _) (h2 S hS)
    · obtain rfl : n = 1 := by omega
      exact h2 S hS
  have high : (clues lam η L).held 1 univ 2 ≤ 4 * L ∧ (clues lam η L).held 2 univ 1 ≤ 4 * L := by
    have h2 : (clues lam η L).held 1 univ 2 ≤ 4 * L := by
      rw [held_succ]; refine (inf'_le _ (mem_univ true)).trans ?_
      rw [cl_fork h0 h1 hL 0 univ hu]; simp [held]
    refine ⟨h2, ?_⟩
    rw [held_succ]; refine (inf'_le _ (mem_univ false)).trans ?_
    rw [pass _ _ _ (by omega), zero_add]; exact h2
  refine ⟨?_, fun U α z2 z1 u2 u1 h => ?_, ?_, ?_⟩
  · rw [bayes_succ]; refine (inf'_le _ (mem_univ true)).trans ?_
    rw [asks _ _ (by omega), (half _ 2 (bayes_none 2)).1]
    have h2 : ∀ s, (clues lam η L).bayes 2 {(s, true), (s, false)} 1 ≤ 2 * lam := fun s => by
      rw [bayes_succ]; refine (inf'_le _ (mem_univ true)).trans ?_
      rw [rest_tells (fun θ hθ θ' hθ' e => ?_) (bayes_one 1), cost, sum_pair (by simp), cl_gap h0 h1 hL, cl_gap h0 h1 hL]
      · cases s <;> simp [clues, sgn] <;> linarith
      · rw [cl_pay, cl_pay] at e; simp only [mem_insert, mem_singleton] at hθ hθ'
        rcases hθ with rfl | rfl <;> rcases hθ' with rfl | rfl <;> cases s <;> simp [sgn] at e ⊢ <;> linarith
    linarith [h2 true, h2 false]
  · have a2 : α 2 univ 0 = false := by
      by_contra h3
      have h4 := h 2 univ 0 false
      rw [Bool.eq_true_of_not_eq_false h3, asks _ _ (by omega), pass _ _ _ (by omega), quiet U 2 0 (by omega) z2] at h4
      linarith
    have a1 : α 1 univ 1 = false := by
      by_contra h3
      have h4 := h 1 univ 1 false
      rw [Bool.eq_true_of_not_eq_false h3, asks _ _ (by omega), pass _ _ _ (by omega), quiet U 1 1 (by omega) z1] at h4
      linarith
    have none : ∀ n x, own (clues lam η L) α n ∅ x = 0 := fun n x => by
      rw [← own_start]; simp [loss]
    rw [own_start, own, a2, pass _ _ _ (by omega), quiet (fun _ => own (clues lam η L) α 2) 2 0 (by omega) (none 2), own, a1, pass _ _ _ (by omega),
      quiet (fun _ => own (clues lam η L) α 1) 1 1 (by omega) (none 1), own, cl_fork h0 h1 hL 0 univ hu]
    simp [own, rest]
  · rw [(half _ 2 (held_none 2)).1]
    have h3 := low {(true, true), (true, false)} (by rw [sum_pair (by simp)]; simp [sgn]) 1 (Or.inl rfl) 2 rfl
    have h4 := low {(false, true), (false, false)} (by rw [sum_pair (by simp)]; simp [sgn]) 1 (Or.inl rfl) 2 rfl
    rw [card_pair (by simp)] at h3 h4
    push_cast at h3 h4; linarith [high.2]
  · rw [(half _ 1 (held_none 1)).2]
    have h3 := low {(true, false), (false, true)} (by rw [sum_pair (by simp)]; simp [sgn]) 2 (Or.inr rfl) 1 rfl
    have h4 := low {(true, true), (false, false)} (by rw [sum_pair (by simp)]; simp [sgn]) 2 (Or.inr rfl) 1 rfl
    rw [card_pair (by simp)] at h3 h4
    push_cast at h3 h4; linarith [high.1]
end Together

/-! ### Doubt and place are not enough -/

section Known

/-- One place. An act pays twice the first sign, one the second, one 0. -/
def choice : Doubt Unit (Option Bool) Bool (Bool × Bool) :=
  ⟨⟨fun _ _ => 0, fun _ a i => if a = some i then (if i then 2 else 1) else 0, fun _ _ => ()⟩, fun θ i => sgn (if i then θ.1 else θ.2), fun _ => 1, fun _ => zero_le_one⟩

lemma ch_pay (θ x a) : choice.G.pay (choice.W θ) x a = match a with | none => 0 | some true => 2 * sgn θ.1 | some false => sgn θ.2 := by
  rcases a with _ | _ | _ <;> simp [choice, Ground.pay, dotProduct]

/-- The first sign known, up or down. The same weight is in doubt, at the same place. -/
def knows (s : Bool) : Finset (Bool × Bool) := {(s, true), (s, false)}

/-- **No `U` of doubt and place alone gives a factor**: not one that is the same whether the first sign was up or down. What is known sets what the doubt can still cost. For Gaussians: the covariance moves by keys alone, but the loss reads the mean too. -/
theorem needs_known {U : ℕ → Finset (Bool × Bool) → Unit → ℝ} {c₀ c₁ : ℝ} {α} (hc₀ : 0 < c₀) (hc₁ : 0 ≤ c₁) (h0 : choice.Below fun n S x => c₀ * U n S x) (h1 : choice.Pays (fun n S x => c₁ * U n S x) α)
    (h : U 1 (knows true) () = U 1 (knows false) ()) : False := by
  have hn : ∀ x a, choice.G.next x a = id x := fun _ _ => rfl
  have z : ∀ S x a, choice.rest choice.bayes 0 S x a = 0 := fun S x a => sum_eq_zero fun _ _ => rfl
  have up : choice.bayes 1 (knows true) () ≤ 0 := by
    rw [bayes_succ]; refine (inf'_le _ (mem_univ (some true))).trans ?_
    rw [z, add_zero]
    refine sum_nonpos fun θ hθ => ?_
    rw [show choice.ρ θ = 1 from rfl, one_mul]
    refine Ground.road_le hn _ 0 () _ fun b => ?_
    simp only [knows, mem_insert, mem_singleton] at hθ
    rcases hθ with rfl | rfl <;> rcases b with _ | _ | _ <;> simp only [ch_pay] <;> norm_num [sgn]
  have down : 1 ≤ choice.bayes 1 (knows false) () := by
    rw [bayes_succ]
    refine le_inf' _ _ fun a _ => ?_
    rw [z, add_zero, cost, knows, sum_pair (by simp), show ∀ θ, choice.ρ θ = 1 from fun _ => rfl, show ∀ θ, choice.ρ θ = 1 from fun _ => rfl, one_mul, one_mul]
    have g1 := Ground.road_ge hn (choice.W (false, true)) 0 () a (some false)
    have g2 := Ground.road_ge hn (choice.W (false, false)) 0 () a none
    have g3 := Ground.gap_nonneg (G := choice.G) (choice.W (false, true)) 0 () a
    have g4 := Ground.gap_nonneg (G := choice.G) (choice.W (false, false)) 0 () a
    rcases a with _ | _ | _ <;> simp only [ch_pay] at g1 g2 <;> norm_num [sgn] at g1 g2 <;> linarith
  have h2 := (disguise h0 h1 1 (knows true) ()).1
  have h3 := (disguise h0 h1 1 (knows false) ()).2
  have h4 : U 1 (knows true) () ≤ 0 := by by_contra h5; have := mul_pos hc₀ (not_le.1 h5); linarith
  have := mul_nonpos_of_nonneg_of_nonpos hc₁ (h ▸ h4); linarith
end Known
end DoubtToGo
end Bamdp

#print axioms Bamdp.DoubtToGo.Doubt.bayes_met
#print axioms Bamdp.DoubtToGo.Doubt.disguise
#print axioms Bamdp.DoubtToGo.Doubt.safe
#print axioms Bamdp.DoubtToGo.Doubt.too_high
#print axioms Bamdp.DoubtToGo.Doubt.foresees
#print axioms Bamdp.DoubtToGo.Doubt.held_near
#print axioms Bamdp.DoubtToGo.arm_right
#print axioms Bamdp.DoubtToGo.half
#print axioms Bamdp.DoubtToGo.doors_right
#print axioms Bamdp.DoubtToGo.own_near
#print axioms Bamdp.DoubtToGo.own_best
#print axioms Bamdp.DoubtToGo.overpays
#print axioms Bamdp.DoubtToGo.two_wrong
#print axioms Bamdp.DoubtToGo.together
#print axioms Bamdp.DoubtToGo.needs_known
