import BamdpNearBayes
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog

/-!
# The price of a nat

Finitely many worlds, any prior, with chance or without. `unknown R`: the entropy of the posterior given the record. `tells`: how far an act brings it down in the mean. `costs`: the mean price of an act, by a price `f θ x a` of one's choice: `gap`, what is given away for good, or `dues`, what is earned short of the rate. By either the loss against being told the world is what was paid, but for one spread `D` (`short_eq`, `short_dues`). By `dues` a walk costs its steps.

* `at_most`: who pays at most `κ` for a nat at every act, and `free` beside it, pays at most `κ H` in all, `H` the prior's entropy, and what `free` adds up to. No length of life in it.
* `must_lose`: who pays at least `κ'` for a nat at every act, and at least `δ` over `L` acts for each nat unknown beyond `h`, pays at least `κ' (H - h)`, but for a part that goes to nought like `1 / N`. `h` is what needn't be known to live well.
* `near_bayes`: so the first is within `κ / κ'` of the second, terms free of `N` apart (and `free`).
* `letters_both`: **both can hold, with one price.** `|B|^n` doors and `n` questions, one for each letter of the right one, even prior: `κ = κ' = C / log |B|`, all agents lose `C n` up to a spread, and asking does no worse. `n = 1` is one question that tells all, `NoChance.price_needed`'s world.
* `doors_loose`: **on the doors alone the two are far apart**, by nature. From above `D (d - 1)`, within about 2 of what every agent loses. From below at most `D log₂ d / 2`: the price of a nat falls from door to door, and the least of them counts. Nats are no measure of what must be lost there, the rank is.
* `moves_lose`: food in an unknown place of any known map. On a row of three places or more it is empty, `D` being more than it gives (`UntilWrongToGo.Row.empty`); counting places gives `(d - 1) / 2 - D` on any map (`map_loses`). By `dues` nats have a price, where `NoChance.Dear` has none. Worth as little as on the doors.
* `rule_earns`: what living by claims earns, exactly, for any `pick` that reads the record: a change of claim costs what the old one promised here less what the new one promises from where one stands, not `D`. Only the sum means something: a constant added to a claim's values moves the single terms at will.

What it does not say. `AtMost` is a property an agent has or hasn't; which acts have it isn't said. It has no term `N E[g]`, but only because it forbids what makes one: an act below the best that tells nothing must go into `free`. `AtLeast` must hold at each posterior that may come, so for a prior that is nearly sure it is near nought (by hand). `letters_both` and the rest of the instances have an even prior and no chance, and there `h = 0`. For the row nothing is shown from above. `D` is the spread of the true claim's values.
Not new in kind. That what is told along a life adds up to the prior's entropy at most, and that regret can be bounded by it, is Russo and Van Roy's (information ratio, 2014 and 2016). Theirs is the squared regret of an act over its nats, which gives `√(Γ H N)`; here the ratio isn't squared, so `N` drops out, and fewer agents have it. That less than all may need to be known is in their later work on satisficing.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace PriceOfNats
open UntilWrong (Step World tot tot_nil tot_cons mean_add mean_mul mean_const)
open SecondHead (Claims along along_nonneg)
open NoChance (gap gap_nonneg told cur rule err)

variable {X A O Θ : Type*} [Fintype O] [Fintype Θ]

/-! ### What a record tells -/

section Post
variable (w : Θ → World X A O) (ρ : Θ → ℝ)

open Classical in
/-- The chance of a world and of the record in it, the acts being given. -/
noncomputable def mass : List (Step X A) → Θ → ℝ
  | [], θ => ρ θ
  | s :: R, θ => mass R θ * ∑ o, if (w θ).step s.x s.a o = s then (w θ).p s.x s.a o else 0

noncomputable def whole (R : List (Step X A)) : ℝ := ∑ θ, mass w ρ R θ

/-- The posterior. -/
noncomputable def post (R : List (Step X A)) (θ : Θ) : ℝ := mass w ρ R θ / whole w ρ R

/-- Nats of the world still unknown: the posterior's entropy. -/
noncomputable def unknown (R : List (Step X A)) : ℝ := ∑ θ, Real.negMulLog (post w ρ R θ)

/-- Nats an act tells about the world, in the mean of the posterior. -/
noncomputable def tells (R : List (Step X A)) (x : X) (a : A) : ℝ := unknown w ρ R - ∑ θ, post w ρ R θ * ∑ o, (w θ).p x a o * unknown w ρ ((w θ).step x a o :: R)

/-- The price of an act, `f θ x a` in world `θ`, in the mean of the posterior. For `f` see `gap` and `dues`. -/
noncomputable def costs (f : Θ → X → A → ℝ) (R : List (Step X A)) (x : X) (a : A) : ℝ := ∑ θ, post w ρ R θ * f θ x a

/-- Records that may come to agent `π`. -/
def Reach (π : List (Step X A) → X → A) (x₀ : X) : List (Step X A) → X → Prop
  | [], x => x = x₀
  | s :: R, x => Reach π x₀ R s.x ∧ s.a = π R s.x ∧ x = s.y ∧ 0 < whole w ρ (s :: R)

/-- **An agent that pays at most `κ` for a nat**, and beyond that `free`. -/
def AtMost (f : Θ → X → A → ℝ) (x₀ : X) (κ : ℝ) (free : List (Step X A) → X → ℝ) (π : List (Step X A) → X → A) : Prop := ∀ R x, Reach w ρ π x₀ R x → costs w ρ f R x (π R x) ≤ κ * tells w ρ R x (π R x) + free R x

/-- **One that pays at least `κ`.** -/
def AtLeast (f : Θ → X → A → ℝ) (x₀ : X) (κ : ℝ) (π : List (Step X A) → X → A) : Prop := ∀ R x, Reach w ρ π x₀ R x → κ * tells w ρ R x (π R x) ≤ costs w ρ f R x (π R x)

/-- The mean over the prior, chance and `n` acts from the start. -/
noncomputable def bar (π : List (Step X A) → X → A) (x₀ : X) (F : Θ → List (Step X A) → ℝ) (n : ℕ) : ℝ := ∑ θ, ρ θ * (w θ).mean π (F θ) n [] x₀

/-- Paid along a record. -/
def spent (f : Θ → X → A → ℝ) (θ : Θ) : List (Step X A) → ℝ := tot fun s => f θ s.x s.a

/-- The mean loss against being told the world. -/
noncomputable def short (c : Claims X A Θ) (π : List (Step X A) → X → A) (x₀ : X) (N : ℕ) : ℝ := ∑ θ, ρ θ * ((w θ).mean (told c θ) (tot Step.r) N [] x₀ - (w θ).mean π (tot Step.r) N [] x₀)
end Post

variable {w : Θ → World X A O} {ρ : Θ → ℝ} {c : Claims X A Θ} {f : Θ → X → A → ℝ} {π : List (Step X A) → X → A} {x₀ : X} {κ D : ℝ}

lemma mass_nonneg (hρ : ∀ θ, 0 ≤ ρ θ) (θ : Θ) : ∀ R, 0 ≤ mass w ρ R θ
  | [] => hρ θ
  | s :: R => mul_nonneg (mass_nonneg hρ θ R) (sum_nonneg fun o _ => by split_ifs; exacts [(w θ).pos _ _ _, le_rfl])

lemma post_nonneg (hρ : ∀ θ, 0 ≤ ρ θ) (R) (θ : Θ) : 0 ≤ post w ρ R θ := div_nonneg (mass_nonneg hρ θ R) (sum_nonneg fun θ _ => mass_nonneg hρ θ R)

lemma whole_post (hρ : ∀ θ, 0 ≤ ρ θ) (R) (θ : Θ) : whole w ρ R * post w ρ R θ = mass w ρ R θ := by
  by_cases h : whole w ρ R = 0
  · rw [h, zero_mul]; exact ((sum_eq_zero_iff_of_nonneg fun θ _ => mass_nonneg hρ θ R).1 h θ (mem_univ θ)).symm
  · exact mul_div_cancel₀ _ h

lemma unknown_nonneg (hρ : ∀ θ, 0 ≤ ρ θ) (R) : 0 ≤ unknown w ρ R := sum_nonneg fun θ _ => Real.negMulLog_nonneg (post_nonneg hρ R θ)
  (div_le_one_of_le₀ (single_le_sum (f := fun θ => mass w ρ R θ) (fun θ _ => mass_nonneg hρ θ R) (mem_univ θ)) (sum_nonneg fun θ _ => mass_nonneg hρ θ R))

lemma unknown_nil (hρ1 : ∑ θ, ρ θ = 1) : unknown w ρ [] = ∑ θ, Real.negMulLog (ρ θ) := by simp [unknown, post, whole, mass, hρ1]

/-- The same mean from a record on, weighted by the chance of the record. -/
noncomputable def on (w : Θ → World X A O) (ρ : Θ → ℝ) (π : List (Step X A) → X → A) (F : Θ → List (Step X A) → ℝ) (n : ℕ) (R : List (Step X A)) (x : X) : ℝ := ∑ θ, mass w ρ R θ * (w θ).mean π (F θ) n R x

open Classical in
/-- What an act may lead to in one of the worlds. -/
noncomputable def news (w : Θ → World X A O) (x : X) (a : A) : Finset (Step X A) := univ.image fun z : Θ × O => (w z.1).step x a z.2

lemma split (x : X) (a : A) (R : List (Step X A)) (F : Θ → Step X A → ℝ) : ∑ θ, mass w ρ R θ * ∑ o, (w θ).p x a o * F θ ((w θ).step x a o) = ∑ s ∈ news w x a, ∑ θ, mass w ρ (s :: R) θ * F θ s := by
  classical
  rw [sum_comm]
  refine sum_congr rfl fun θ _ => ?_
  have h : ∀ s ∈ news w x a, mass w ρ (s :: R) θ * F θ s = ∑ o, if (w θ).step x a o = s then mass w ρ R θ * ((w θ).p x a o * F θ ((w θ).step x a o)) else 0 := fun s hs => by
    obtain ⟨z, -, rfl⟩ := mem_image.1 hs
    change mass w ρ R θ * (∑ o, if (w θ).step x a o = (w z.1).step x a z.2 then (w θ).p x a o else 0) * F θ _ = _
    rw [mul_assoc, sum_mul, mul_sum]
    refine sum_congr rfl fun o _ => ?_
    by_cases e : (w θ).step x a o = (w z.1).step x a z.2
    · rw [ite_eq_left e, ite_eq_left e, e]
    · rw [ite_eq_right e, ite_eq_right e, zero_mul, mul_zero]
  rw [sum_congr rfl h, sum_comm, mul_sum]
  refine sum_congr rfl fun o _ => ?_
  rw [sum_ite_eq, ite_eq_left (show _ ∈ news w x a from mem_image.2 ⟨(θ, o), mem_univ _, rfl⟩)]

lemma on_succ (F : Θ → List (Step X A) → ℝ) (n : ℕ) (R : List (Step X A)) (x : X) : on w ρ π F (n + 1) R x = ∑ s ∈ news w x (π R x), on w ρ π F n (s :: R) s.y :=
  split x (π R x) R fun θ s => (w θ).mean π (F θ) n (s :: R) s.y

lemma on_dead (hρ : ∀ θ, 0 ≤ ρ θ) {R : List (Step X A)} (h : ¬ 0 < whole w ρ R) (F : Θ → List (Step X A) → ℝ) (n x) : on w ρ π F n R x = 0 := by
  have h0 : whole w ρ R = 0 := le_antisymm (not_lt.1 h) (sum_nonneg fun θ _ => mass_nonneg hρ θ R)
  exact sum_eq_zero fun θ _ => by rw [(sum_eq_zero_iff_of_nonneg fun θ _ => mass_nonneg hρ θ R).1 h0 θ (mem_univ θ), zero_mul]

/-- What holds at each record that may come, holds in the mean at each time. -/
lemma lift (hρ : ∀ θ, 0 ≤ ρ θ) {F G : Θ → List (Step X A) → ℝ} {m k : ℕ} (h : ∀ R x, Reach w ρ π x₀ R x → on w ρ π F m R x ≤ on w ρ π G k R x) : ∀ n R x, Reach w ρ π x₀ R x → on w ρ π F (n + m) R x ≤ on w ρ π G (n + k) R x
  | 0, R, x, hR => by simpa using h R x hR
  | n + 1, R, x, hR => by
    classical
    rw [add_right_comm n 1 m, add_right_comm n 1 k, on_succ, on_succ]
    refine sum_le_sum fun s hs => ?_
    by_cases h0 : 0 < whole w ρ (s :: R)
    · obtain ⟨z, -, rfl⟩ := mem_image.1 hs
      exact lift hρ h n _ _ ⟨hR, rfl, rfl, h0⟩
    · rw [on_dead hρ h0, on_dead hρ h0]

lemma bar_lift (hρ : ∀ θ, 0 ≤ ρ θ) {F G : Θ → List (Step X A) → ℝ} {m k : ℕ} (h : ∀ R x, Reach w ρ π x₀ R x → on w ρ π F m R x ≤ on w ρ π G k R x) (n : ℕ) : bar w ρ π x₀ F (n + m) ≤ bar w ρ π x₀ G (n + k) := lift hρ h n [] x₀ rfl

lemma bar_add (F G : Θ → List (Step X A) → ℝ) (n) : bar w ρ π x₀ (fun θ R => F θ R + G θ R) n = bar w ρ π x₀ F n + bar w ρ π x₀ G n := by simp only [bar, mean_add, mul_add, sum_add_distrib]

lemma bar_mul (b : ℝ) (F : Θ → List (Step X A) → ℝ) (n) : bar w ρ π x₀ (fun θ R => b * F θ R) n = b * bar w ρ π x₀ F n := by
  simp only [bar, mean_mul, mul_sum]; exact sum_congr rfl fun θ _ => by ring

lemma bar_const (hρ1 : ∑ θ, ρ θ = 1) (b : ℝ) (n) : bar w ρ π x₀ (fun _ _ => b) n = b := by simp only [bar, mean_const, ← sum_mul, hρ1, one_mul]

lemma bar_mono (hρ : ∀ θ, 0 ≤ ρ θ) {F G : Θ → List (Step X A) → ℝ} (h : ∀ θ R, F θ R ≤ G θ R) (n) : bar w ρ π x₀ F n ≤ bar w ρ π x₀ G n :=
  sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (UntilWrong.mean_le (x₀ := x₀) n (fun R _ _ _ => h θ R) n [] x₀ (by simp) rfl) (hρ θ)

/-- One act: `g` is taken in and `κ` paid back for each nat told. -/
lemma one_act (hρ : ∀ θ, 0 ≤ ρ θ) (g : Θ → List (Step X A) → X → A → ℝ) (κ : ℝ) (R : List (Step X A)) (x : X) :
    on w ρ π (fun θ R => along (fun R s => g θ R s.x s.a) R + κ * unknown w ρ R) 1 R x - on w ρ π (fun θ R => along (fun R s => g θ R s.x s.a) R + κ * unknown w ρ R) 0 R x =
      whole w ρ R * (∑ θ, post w ρ R θ * g θ R x (π R x) - κ * tells w ρ R x (π R x)) := by
  have e1 : ∀ θ, (w θ).mean π (fun R => along (fun R s => g θ R s.x s.a) R + κ * unknown w ρ R) 1 R x = g θ R x (π R x) + along (fun R s => g θ R s.x s.a) R + κ * ∑ o, (w θ).p x (π R x) o * unknown w ρ ((w θ).step x (π R x) o :: R) := fun θ => by
    simp only [World.mean, along, World.step, mul_add, sum_add_distrib, ← sum_mul, (w θ).one, one_mul, mul_sum]
    congr 1; exact sum_congr rfl fun o _ => by ring
  have e2 : whole w ρ R * unknown w ρ R = ∑ θ, mass w ρ R θ * unknown w ρ R := by rw [whole, sum_mul]
  have e3 : ∀ f : Θ → ℝ, whole w ρ R * ∑ θ, post w ρ R θ * f θ = ∑ θ, mass w ρ R θ * f θ := fun f => by rw [mul_sum]; exact sum_congr rfl fun θ _ => by rw [← mul_assoc, whole_post hρ]
  have e4 : whole w ρ R * (∑ θ, post w ρ R θ * g θ R x (π R x) - κ * tells w ρ R x (π R x)) = whole w ρ R * ∑ θ, post w ρ R θ * g θ R x (π R x) - κ * (whole w ρ R * unknown w ρ R) +
      κ * (whole w ρ R * ∑ θ, post w ρ R θ * ∑ o, (w θ).p x (π R x) o * unknown w ρ ((w θ).step x (π R x) o :: R)) := by rw [tells]; ring
  rw [e4, e2, e3, e3]
  simp only [on, e1]
  simp only [World.mean, mul_sum (s := univ (α := Θ)), ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun θ _ => by ring

/-- **The chain rule.** What is paid for nats, act by act, is paid in all for no more nats than there were. With chance or without. -/
lemma chain (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (g : Θ → List (Step X A) → X → A → ℝ) (κ : ℝ) (h : ∀ R x, Reach w ρ π x₀ R x → ∑ θ, post w ρ R θ * g θ R x (π R x) ≤ κ * tells w ρ R x (π R x)) :
    ∀ n, bar w ρ π x₀ (fun θ R => along (fun R s => g θ R s.x s.a) R) n + κ * bar w ρ π x₀ (fun _ R => unknown w ρ R) n ≤ κ * unknown w ρ []
  | 0 => by simp [bar, World.mean, along, ← sum_mul, hρ1]
  | n + 1 => by
    refine le_trans ?_ (chain hρ hρ1 g κ h n)
    have := bar_lift (x₀ := x₀) hρ (F := fun θ R => along (fun R s => g θ R s.x s.a) R + κ * unknown w ρ R) (G := fun θ R => along (fun R s => g θ R s.x s.a) R + κ * unknown w ρ R) (m := 1) (k := 0) (π := π) (fun R x hR => by
      have h1 := one_act (w := w) (π := π) hρ g κ R x
      have h2 : whole w ρ R * (∑ θ, post w ρ R θ * g θ R x (π R x) - κ * tells w ρ R x (π R x)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (sum_nonneg fun θ _ => mass_nonneg (w := w) hρ θ R) (sub_nonpos.2 (h R x hR))
      linarith) n
    rwa [bar_add, bar_add, bar_mul, bar_mul] at this

lemma spent_eq (θ : Θ) : ∀ R, spent f θ R = along (fun _ s => f θ s.x s.a) R
  | [] => rfl
  | s :: R => by simp only [spent, tot_cons, along] at *; rw [← spent_eq θ R]; rfl

/-! ### From above -/

/-- Paid at most `κ` a nat, no more than `κ` for each nat of the prior is given away, however long the life. -/
theorem at_most (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {free : List (Step X A) → X → ℝ} (h : AtMost w ρ f x₀ κ free π) (N : ℕ) :
    bar w ρ π x₀ (fun θ => spent f θ) N ≤ κ * (unknown w ρ [] - bar w ρ π x₀ (fun _ R => unknown w ρ R) N) + bar w ρ π x₀ (fun _ => along fun R s => free R s.x) N := by
  have h1 := chain (w := w) (x₀ := x₀) hρ hρ1 (fun θ R x a => f θ x a - free R x) κ (fun R x hR => by
    have h2 := h R x hR
    have h3 : ∑ θ, post w ρ R θ * free R x ≤ free R x ∨ whole w ρ R = 0 := by
      by_cases h0 : whole w ρ R = 0
      · exact Or.inr h0
      · left; rw [← sum_mul]; simp only [post, ← sum_div]; rw [show ∑ θ, mass w ρ R θ = whole w ρ R from rfl, div_self h0, one_mul]
    have hw : 0 < whole w ρ R := by cases R with
      | nil => simp [whole, mass, hρ1]
      | cons s R => exact hR.2.2.2
    have h4 : ∑ θ, post w ρ R θ = 1 := by simp only [post, ← sum_div]; exact div_self hw.ne'
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, h4, one_mul]; unfold costs at h2; linarith) N
  have e : ∀ (θ : Θ) (R : List (Step X A)), along (fun R s => f θ s.x s.a - free R s.x) R = spent f θ R + -1 * along (fun R s => free R s.x) R := by
    intro θ R
    rw [spent_eq]
    induction R with
    | nil => simp [along]
    | cons s R ih => simp only [along, ih]; ring
  simp only [e] at h1
  rw [bar_add (fun θ R => spent f θ R) (fun _ R => -1 * along (fun R s => free R s.x) R), bar_mul] at h1
  linarith

/-! ### From below -/

/-- Paid at least `κ` a nat, that much for each nat come to be known. -/
theorem at_least (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (h : AtLeast w ρ f x₀ κ π) (N : ℕ) :
    κ * (unknown w ρ [] - bar w ρ π x₀ (fun _ R => unknown w ρ R) N) ≤ bar w ρ π x₀ (fun θ => spent f θ) N := by
  have h1 := chain (w := w) (x₀ := x₀) hρ hρ1 (fun θ _ x a => -1 * f θ x a) (-κ) (fun R x hR => by
    have h2 := h R x hR
    have : ∑ θ, post w ρ R θ * (-1 * f θ x (π R x)) = -costs w ρ f R x (π R x) := by rw [costs, ← sum_neg_distrib]; exact sum_congr rfl fun θ _ => by ring
    rw [this]; linarith) N
  have e : ∀ (θ : Θ) (R : List (Step X A)), along (fun _ s => -1 * f θ s.x s.a) R = -1 * spent f θ R := by
    intro θ R
    rw [spent_eq]
    induction R with
    | nil => simp [along]
    | cons s R ih => simp only [along, ih]; ring
  simp only [e] at h1
  rw [bar_mul] at h1
  linarith

/-- **Not knowing has a price as well**: whatever is known, the next `L` acts give away `δ` for each nat unknown beyond `h`. So `h` nats need not be known to live well. -/
def Needed (w : Θ → World X A O) (ρ : Θ → ℝ) (f : Θ → X → A → ℝ) (x₀ : X) (δ h : ℝ) (L : ℕ) (π : List (Step X A) → X → A) : Prop :=
  ∀ R x, Reach w ρ π x₀ R x → ∑ θ, post w ρ R θ * spent f θ R + δ * (unknown w ρ R - h) ≤ ∑ θ, post w ρ R θ * (w θ).mean π (spent f θ) L R x

lemma whole_pos (hρ1 : ∑ θ, ρ θ = 1) {R : List (Step X A)} {x : X} (h : Reach w ρ π x₀ R x) : 0 < whole w ρ R := by
  cases R with
  | nil => simp [whole, mass, hρ1]
  | cons s R => exact h.2.2.2

lemma post_sum (hρ1 : ∑ θ, ρ θ = 1) {R : List (Step X A)} {x : X} (h : Reach w ρ π x₀ R x) : ∑ θ, post w ρ R θ = 1 := by
  simp only [post, ← sum_div]; exact div_self (whole_pos hρ1 h).ne'

lemma spent_grows (hf : ∀ θ x a, 0 ≤ f θ x a) (hρ : ∀ θ, 0 ≤ ρ θ) : Monotone (bar w ρ π x₀ fun θ => spent f θ) := monotone_nat_of_le_succ fun n =>
  bar_lift (m := 0) (k := 1) hρ (fun R x _ => sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (by
    simp only [World.mean, spent, tot_cons, mul_add, sum_add_distrib, ← sum_mul, (w θ).one, one_mul, World.step]
    linarith [hf θ x (π R x)]) (mass_nonneg hρ θ R)) n

/-- **What must be given away**, no matter what is known at the end: `κ` for each nat of the prior beyond the `h` that needn't be known, but for a part that goes to nought as the life gets long. -/
theorem must_lose (hf : ∀ θ x a, 0 ≤ f θ x a) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {δ h : ℝ} {L K N : ℕ} (hκ : 0 ≤ κ) (hδ : 0 < δ) (hK : 1 ≤ K) (hN : L * K ≤ N) (h1 : AtLeast w ρ f x₀ κ π) (h2 : Needed w ρ f x₀ δ h L π) :
    κ * (unknown w ρ [] - h) ≤ (1 + κ / (δ * K)) * bar w ρ π x₀ (fun θ => spent f θ) N := by
  set sp := bar w ρ π x₀ fun θ => spent f θ with hsp
  set un := bar w ρ π x₀ fun _ R => unknown w ρ R
  have step : ∀ n, sp n + δ * (un n - h) ≤ sp (n + L) := fun n => by
    have := bar_lift (x₀ := x₀) (π := π) hρ (F := fun θ R => spent f θ R + δ * (unknown w ρ R + -h)) (G := fun θ => spent f θ) (m := 0) (k := L) (fun R x hR => by
      have h3 := mul_le_mul_of_nonneg_left (h2 R x hR) (whole_pos hρ1 hR).le
      rw [mul_add, mul_sum, mul_sum, ← mul_assoc] at h3
      simp only [← mul_assoc, whole_post hρ] at h3
      simp only [on, World.mean, mul_add, sum_add_distrib, ← sum_mul]
      refine le_trans (le_of_eq ?_) h3
      rw [whole]; ring) n
    rw [bar_add (fun θ R => spent f θ R) (fun _ R => δ * (unknown w ρ R + -h)), bar_mul, bar_add (fun _ R => unknown w ρ R) (fun _ _ => -h), bar_const hρ1] at this
    exact this
  have all : ∀ k : ℕ, δ * ∑ j ∈ range k, (un (L * j) - h) ≤ sp (L * k) := fun k => by
    induction k with
    | zero => simp [hsp, bar, World.mean, spent]
    | succ k ih => rw [sum_range_succ, mul_add, mul_add_one]; linarith [step (L * k)]
  have hK0 : (0 : ℝ) < K := by exact_mod_cast hK
  obtain ⟨k, hk, hle⟩ : ∃ k ∈ range K, δ * K * (un (L * k) - h) ≤ sp N := by
    by_contra hc
    push Not at hc
    have h4 := sum_lt_sum_of_nonempty (nonempty_range_iff.2 (by omega : K ≠ 0)) hc
    rw [sum_const, card_range, nsmul_eq_mul, ← mul_sum] at h4
    have h5 := (all K).trans (spent_grows (w := w) (f := f) (π := π) (x₀ := x₀) hf hρ hN)
    have h6 := mul_le_mul_of_nonneg_left h5 hK0.le
    linarith
  have h7 := at_least (x₀ := x₀) hρ hρ1 h1 (L * k)
  have h8 := spent_grows (w := w) (f := f) (π := π) (x₀ := x₀) hf hρ ((Nat.mul_le_mul_left L (mem_range.1 hk).le).trans hN)
  have h9 : un (L * k) - h ≤ sp N / (δ * K) := by rw [le_div_iff₀ (by positivity)]; linarith
  have h10 := mul_le_mul_of_nonneg_left h9 hκ
  have h11 : κ / (δ * K) * sp N = κ * (sp N / (δ * K)) := by ring
  rw [add_mul, one_mul, h11]
  change κ * (_ - un _) ≤ sp _ at h7
  change sp _ ≤ sp _ at h8
  linarith

/-! ### Loss -/

/-- Claim `θ` solves its equation in world `θ`, in the mean. -/
def Closed (w : Θ → World X A O) (c : Claims X A Θ) : Prop := ∀ θ x a, c.q θ x a = ∑ o, (w θ).p x a o * c.target θ ((w θ).step x a o)

/-- Where a record ends. -/
def at' (x₀ : X) : List (Step X A) → X
  | [] => x₀
  | s :: _ => s.y

lemma earns_eq (hc : Closed w c) (θ : Θ) (π : List (Step X A) → X → A) : ∀ n R x, x = at' x₀ R → (w θ).mean π (fun R => tot Step.r R + (c.v θ (at' x₀ R) + spent (gap c) θ R)) n R x = tot Step.r R + (c.v θ x + spent (gap c) θ R) + n * c.rate θ
  | 0, R, x, h => by simp [World.mean, h]
  | n + 1, R, x, h => by
    have h1 := hc θ x (π R x)
    simp only [Claims.target, World.step] at h1
    simp only [World.mean]
    have ih := fun o => earns_eq hc θ π n ((w θ).step x (π R x) o :: R) ((w θ).next x (π R x) o) rfl
    simp only [ih]
    have e : ∀ o, (w θ).p x (π R x) o * (tot Step.r ((w θ).step x (π R x) o :: R) + (c.v θ ((w θ).next x (π R x) o) + spent (gap c) θ ((w θ).step x (π R x) o :: R)) + n * c.rate θ) =
        (w θ).p x (π R x) o * ((w θ).pay x (π R x) o - c.rate θ + c.v θ ((w θ).next x (π R x) o)) + (w θ).p x (π R x) o * (tot Step.r R + (gap c θ x (π R x) + spent (gap c) θ R) + (n + 1) * c.rate θ) := fun o => by
      simp only [tot_cons, spent, World.step]; ring
    rw [sum_congr rfl fun o _ => e o, sum_add_distrib, ← h1, ← sum_mul, (w θ).one, one_mul, gap]; push_cast; ring

lemma told_free (θ : Θ) : ∀ n R x, (w θ).mean (told c θ) (spent (gap c) θ) n R x = spent (gap c) θ R
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, told_free θ n]
    simp [spent, World.step, gap, told, Claims.v, ← sum_mul, (w θ).one]

/-- What is given away is what is lost, but for a spread at the end. -/
theorem short_eq (hc : Closed w c) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (N : ℕ) : |short w ρ c π x₀ N - bar w ρ π x₀ (fun θ => spent (gap c) θ) N| ≤ D := by
  have one : ∀ θ, |(w θ).mean (told c θ) (tot Step.r) N [] x₀ - (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean π (spent (gap c) θ) N [] x₀| ≤ D := fun θ => by
    have form : ∀ π' : List (Step X A) → X → A, (w θ).mean π' (tot Step.r) N [] x₀ + ((w θ).mean π' (fun R => c.v θ (at' x₀ R)) N [] x₀ + (w θ).mean π' (spent (gap c) θ) N [] x₀) = c.v θ x₀ + N * c.rate θ := fun π' => by
      have h := earns_eq (x₀ := x₀) hc θ π' N [] x₀ rfl
      rw [mean_add, mean_add] at h
      refine Eq.trans h ?_
      simp [spent]
    have h1 := form π
    have h2 := form (told c θ)
    rw [told_free, show spent (gap c) θ [] = 0 from rfl] at h2
    have b : ∀ π' : List (Step X A) → X → A, |(w θ).mean π' (fun R => c.v θ (at' x₀ R)) N [] x₀ - (w θ).mean π (fun R => c.v θ (at' x₀ R)) N [] x₀| ≤ D := fun π' => by
      -- both lie between the least and the most of `v`
      have hle : ∀ (F : List (Step X A) → ℝ) (b : ℝ) (π' : List (Step X A) → X → A), (∀ R, F R ≤ b) → (w θ).mean π' F N [] x₀ ≤ b := fun F b π' h => by
        have := UntilWrong.mean_le (w := w θ) (π := π') (x₀ := x₀) (F := F) (G := fun _ => b) N (fun R _ _ _ => h R) N [] x₀ (by simp) rfl
        rwa [mean_const] at this
      have two : ∀ π₁ π₂ : List (Step X A) → X → A, (w θ).mean π₁ (fun R => c.v θ (at' x₀ R)) N [] x₀ ≤ D + (w θ).mean π₂ (fun R => c.v θ (at' x₀ R)) N [] x₀ := fun π₁ π₂ => by
        refine hle _ _ π₁ fun R => ?_
        have h3 := hle (fun R' => -1 * c.v θ (at' x₀ R')) (D - c.v θ (at' x₀ R)) π₂ fun R' => by linarith [hD θ (at' x₀ R) (at' x₀ R')]
        rw [mean_mul] at h3; linarith
      rw [abs_le]; constructor <;> linarith [two π' π, two π π']
    have h3 := abs_le.1 (b (told c θ))
    rw [abs_le]; constructor <;> linarith [h3.1, h3.2]
  have e : short w ρ c π x₀ N - bar w ρ π x₀ (fun θ => spent (gap c) θ) N = ∑ θ, ρ θ * ((w θ).mean (told c θ) (tot Step.r) N [] x₀ - (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean π (spent (gap c) θ) N [] x₀) := by
    rw [short, bar, ← sum_sub_distrib]; exact sum_congr rfl fun θ _ => by ring
  rw [e]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun θ _ => ?_).trans_eq (by rw [← sum_mul, hρ1, one_mul]))
  rw [abs_mul, abs_of_nonneg (hρ θ)]; exact mul_le_mul_of_nonneg_left (one θ) (hρ θ)

/-- What an act earns short of the claim's rate, in the mean of chance. A walk costs its steps, which `gap` calls free where it leads the right way. -/
def dues (w : Θ → World X A O) (c : Claims X A Θ) (θ : Θ) (x : X) (a : A) : ℝ := c.rate θ - ∑ o, (w θ).p x a o * (w θ).pay x a o

lemma dues_eq (θ : Θ) (π : List (Step X A) → X → A) : ∀ n R x, (w θ).mean π (fun R => tot Step.r R + spent (dues w c) θ R) n R x = tot Step.r R + spent (dues w c) θ R + n * c.rate θ
  | 0, R, x => by simp [World.mean]
  | n + 1, R, x => by
    simp only [World.mean, dues_eq θ π n]
    have e : ∀ o, (w θ).p x (π R x) o * (tot Step.r ((w θ).step x (π R x) o :: R) + spent (dues w c) θ ((w θ).step x (π R x) o :: R) + n * c.rate θ) =
        (w θ).p x (π R x) o * (w θ).pay x (π R x) o + (w θ).p x (π R x) o * (tot Step.r R + (dues w c θ x (π R x) + spent (dues w c) θ R) + n * c.rate θ) := fun o => by
      simp only [tot_cons, spent, World.step]; ring
    rw [sum_congr rfl fun o _ => e o, sum_add_distrib, ← sum_mul, (w θ).one, one_mul, dues]; push_cast; ring

/-- By that price too the loss is what was paid, but for a spread. -/
theorem short_dues (hc : Closed w c) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (N : ℕ) : |short w ρ c π x₀ N - bar w ρ π x₀ (fun θ => spent (dues w c) θ) N| ≤ D := by
  have one : ∀ θ, |(w θ).mean (told c θ) (tot Step.r) N [] x₀ - (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean π (spent (dues w c) θ) N [] x₀| ≤ D := fun θ => by
    have h1 : (w θ).mean π (tot Step.r) N [] x₀ + (w θ).mean π (spent (dues w c) θ) N [] x₀ = N * c.rate θ := by
      have h := dues_eq (w := w) (c := c) θ π N [] x₀
      rw [mean_add] at h
      exact h.trans (by simp [spent])
    have h2 : (w θ).mean (told c θ) (tot Step.r) N [] x₀ + ((w θ).mean (told c θ) (fun R => c.v θ (at' x₀ R)) N [] x₀ + (w θ).mean (told c θ) (spent (gap c) θ) N [] x₀) = c.v θ x₀ + N * c.rate θ := by
      have h := earns_eq (x₀ := x₀) hc θ (told c θ) N [] x₀ rfl
      rw [mean_add, mean_add] at h
      exact h.trans (by simp [spent])
    rw [told_free, show spent (gap c) θ [] = 0 from rfl] at h2
    have h3 := UntilWrong.mean_le (w := w θ) (π := told c θ) (x₀ := x₀) (F := fun R => c.v θ (at' x₀ R)) (G := fun _ => D + c.v θ x₀) N (fun R _ _ _ => by linarith [hD θ (at' x₀ R) x₀]) N [] x₀ (by simp) rfl
    have h4 := UntilWrong.mean_le (w := w θ) (π := told c θ) (x₀ := x₀) (G := fun R => c.v θ (at' x₀ R)) (F := fun _ => c.v θ x₀ - D) N (fun R _ _ _ => by linarith [hD θ x₀ (at' x₀ R)]) N [] x₀ (by simp) rfl
    rw [mean_const] at h3 h4
    rw [abs_le]; constructor <;> linarith
  have e : short w ρ c π x₀ N - bar w ρ π x₀ (fun θ => spent (dues w c) θ) N = ∑ θ, ρ θ * ((w θ).mean (told c θ) (tot Step.r) N [] x₀ - (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean π (spent (dues w c) θ) N [] x₀) := by
    rw [short, bar, ← sum_sub_distrib]; exact sum_congr rfl fun θ _ => by ring
  rw [e]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun θ _ => ?_).trans_eq (by rw [← sum_mul, hρ1, one_mul]))
  rw [abs_mul, abs_of_nonneg (hρ θ)]; exact mul_le_mul_of_nonneg_left (one θ) (hρ θ)

/-- **Within `κ / κ'` of any agent.** Who pays at most `κ` for a nat, against who pays at least `κ'` and needs all but `h` of them, lots `z` and all. By `short_eq` the price may be `gap`, by `short_dues` it may be `dues`. -/
theorem near_bayes {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) {π' : Ω → List (Step X A) → X → A} (hf : ∀ θ x a, 0 ≤ f θ x a) {N : ℕ} (hs : ∀ π, |short w ρ c π x₀ N - bar w ρ π x₀ (fun θ => spent f θ) N| ≤ D) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1)
    {δ h κ' : ℝ} {L K : ℕ} (hκ : 0 ≤ κ) (hκ' : 0 < κ') (hδ : 0 < δ) (hK : 1 ≤ K) (hN : L * K ≤ N) {free : List (Step X A) → X → ℝ} (h0 : AtMost w ρ f x₀ κ free π) (h1 : ∀ z, AtLeast w ρ f x₀ κ' (π' z)) (h2 : ∀ z, Needed w ρ f x₀ δ h L (π' z)) :
    short w ρ c π x₀ N ≤ κ / κ' * ((1 + κ' / (δ * K)) * (∑ z, μ z * short w ρ c (π' z) x₀ N + D)) + κ * h + bar w ρ π x₀ (fun _ => along fun R s => free R s.x) N + D := by
  have a1 := at_most hρ hρ1 h0 N
  have a2 := (abs_le.1 (hs π)).2
  have hK0 : (0 : ℝ) < K := by exact_mod_cast hK
  have a3 : κ' * (unknown w ρ [] - h) ≤ (1 + κ' / (δ * K)) * (∑ z, μ z * short w ρ c (π' z) x₀ N + D) := by
    have one : ∀ z, κ' * (unknown w ρ [] - h) ≤ (1 + κ' / (δ * K)) * (short w ρ c (π' z) x₀ N + D) := fun z => by
      have b1 := must_lose hf hρ hρ1 hκ'.le hδ hK hN (h1 z) (h2 z)
      have b2 := (abs_le.1 (hs (π' z))).1
      exact b1.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
    have := sum_le_sum fun z (_ : z ∈ univ) => mul_le_mul_of_nonneg_left (one z) (hμ z)
    rw [← sum_mul, hμ1, one_mul] at this
    refine this.trans (le_of_eq ?_)
    have e : ∀ z, μ z * ((1 + κ' / (δ * K)) * (short w ρ c (π' z) x₀ N + D)) = (1 + κ' / (δ * K)) * (μ z * short w ρ c (π' z) x₀ N) + (1 + κ' / (δ * K)) * D * μ z := fun z => by ring
    rw [sum_congr rfl fun z _ => e z, sum_add_distrib, ← mul_sum, ← mul_sum, hμ1]; ring
  have a4 := mul_le_mul_of_nonneg_left a3 (div_nonneg hκ hκ'.le)
  have a5 : κ / κ' * (κ' * (unknown w ρ [] - h)) = κ * (unknown w ρ [] - h) := by rw [← mul_assoc, div_mul_cancel₀ _ hκ'.ne']
  have a6 : 0 ≤ κ * bar w ρ π x₀ (fun _ R => unknown w ρ R) N := by
    refine mul_nonneg hκ (le_trans (le_of_eq ?_) (bar_mono hρ (fun _ R => unknown_nonneg (w := w) hρ R) N))
    rw [bar_const hρ1 0]
  linarith

/-! ### Act by act -/

lemma one_spent (hρ : ∀ θ, 0 ≤ ρ θ) (κ : ℝ) (R : List (Step X A)) (x : X) :
    on w ρ π (fun θ R => spent f θ R + κ * unknown w ρ R) 1 R x - on w ρ π (fun θ R => spent f θ R + κ * unknown w ρ R) 0 R x = whole w ρ R * (costs w ρ f R x (π R x) - κ * tells w ρ R x (π R x)) := by
  simpa only [spent_eq, costs] using one_act (w := w) (π := π) hρ (fun θ _ x a => f θ x a) κ R x

/-- `Needed` where nothing is told or paid at some states, but not twice running. -/
lemma needed_of_act (hf : ∀ θ x a, 0 ≤ f θ x a) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {δ : ℝ} (hδ : 0 ≤ δ) {Idle : X → Prop} (hi : ∀ R x, Reach w ρ π x₀ R x → Idle x → tells w ρ R x (π R x) ≤ 0 ∧ ∀ θ o, ¬ Idle ((w θ).next x (π R x) o))
    (h : ∀ R x, Reach w ρ π x₀ R x → ¬ Idle x → δ * unknown w ρ R ≤ costs w ρ f R x (π R x)) : Needed w ρ f x₀ δ 0 2 π := fun R x hR => by
  classical
  have awake : ∀ R x, Reach w ρ π x₀ R x → ¬ Idle x → on w ρ π (fun θ R => spent f θ R + δ * unknown w ρ R) 0 R x ≤ on w ρ π (fun θ => spent f θ) 1 R x := fun R x hR hx => by
    have h1 := one_spent (w := w) (f := f) (π := π) hρ 0 R x
    have h2 := mul_le_mul_of_nonneg_left (h R x hR hx) (whole_pos hρ1 hR).le
    have h3 : on w ρ π (fun θ R => spent f θ R + δ * unknown w ρ R) 0 R x = on w ρ π (fun θ => spent f θ) 0 R x + whole w ρ R * (δ * unknown w ρ R) := by simp only [on, World.mean, mul_add, sum_add_distrib, whole, sum_mul]
    simp only [zero_mul, add_zero, sub_zero] at h1
    rw [h3]; linarith
  have grow : ∀ R x, on w ρ π (fun θ => spent f θ) 1 R x ≤ on w ρ π (fun θ => spent f θ) 2 R x := fun R x => by
    have one : ∀ (n : ℕ) (θ : Θ) R x, (w θ).mean π (spent f θ) n R x ≤ (w θ).mean π (spent f θ) (n + 1) R x := fun n θ => by
      induction n with
      | zero => intro R x; simp only [World.mean, spent, tot_cons, mul_add, sum_add_distrib, ← sum_mul, (w θ).one, one_mul, World.step]; linarith [hf θ x (π R x)]
      | succ n ih => intro R x; exact UntilWrong.avg_le fun o => ih _ _
    exact sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (one 1 θ R x) (mass_nonneg hρ θ R)
  have key : on w ρ π (fun θ R => spent f θ R + δ * unknown w ρ R) 0 R x ≤ on w ρ π (fun θ => spent f θ) 2 R x := by
    by_cases hx : Idle x
    · have h1 := one_spent (w := w) (f := f) (π := π) hρ δ R x
      have h2 : 0 ≤ costs w ρ f R x (π R x) := sum_nonneg fun θ _ => mul_nonneg (post_nonneg hρ R θ) (hf θ x _)
      have h3 := mul_nonneg (whole_pos hρ1 hR).le (by linarith [mul_nonneg hδ (neg_nonneg.2 (hi R x hR hx).1)] : 0 ≤ costs w ρ f R x (π R x) - δ * tells w ρ R x (π R x))
      have h4 : on w ρ π (fun θ R => spent f θ R + δ * unknown w ρ R) 1 R x ≤ on w ρ π (fun θ => spent f θ) 2 R x := by
        rw [on_succ, on_succ]
        refine sum_le_sum fun s hs => ?_
        by_cases h0 : 0 < whole w ρ (s :: R)
        · obtain ⟨z, -, rfl⟩ := mem_image.1 hs
          exact awake _ _ ⟨hR, rfl, rfl, h0⟩ ((hi R x hR hx).2 z.1 z.2)
        · rw [on_dead hρ h0, on_dead hρ h0]
      linarith
    · exact (awake R x hR hx).trans (grow R x)
  have hw := whole_pos hρ1 hR
  rw [← mul_le_mul_iff_right₀ hw, mul_add, mul_sum, mul_sum]
  simp only [← mul_assoc, whole_post hρ]
  refine le_trans (le_of_eq ?_) key
  simp only [on, World.mean, mul_add, sum_add_distrib, whole, sum_mul]
  congr 1; exact sum_congr rfl fun θ _ => by ring

/-! ### Without chance, an even prior -/

section Even
open NoChance (Body True' loss)

/-- A world without chance, as one with. -/
def still (w : Θ → Body X A) (θ : Θ) : World X A Unit where
  p _ _ _ := 1
  pay x a _ := (w θ).pay x a
  next x a _ := (w θ).next x a
  pos _ _ _ := zero_le_one
  one _ _ := by simp

noncomputable def even (Θ : Type*) [Fintype Θ] : Θ → ℝ := fun _ => (Fintype.card Θ : ℝ)⁻¹

open Classical in
/-- Worlds in which the record could have been. -/
noncomputable def opens (w : Θ → Body X A) (R : List (Step X A)) : Finset Θ := {θ | ∀ s ∈ R, (w θ).step s.x s.a = s}

variable {b : Θ → Body X A}

lemma still_life (π : List (Step X A) → X → A) (x₀ : X) (θ : Θ) (F : List (Step X A) → ℝ) : ∀ n m, (still b θ).mean π F n ((b θ).life π x₀ m).1 ((b θ).life π x₀ m).2 = F ((b θ).life π x₀ (m + n)).1
  | 0, _ => rfl
  | n + 1, m => by
    have h := still_life π x₀ θ F n (m + 1)
    simp only [World.mean, univ_unique, sum_singleton]
    rw [show m + (n + 1) = m + 1 + n by ring, ← h]
    exact one_mul _

lemma short_still (N : ℕ) : short (still b) ρ c π x₀ N = ∑ θ, ρ θ * loss b c π x₀ N θ := by
  refine sum_congr rfl fun θ _ => ?_
  have h := fun π' => still_life (b := b) π' x₀ θ (tot Step.r) N 0
  simp only [Nat.zero_add] at h
  rw [loss]; congr 1; exact congrArg₂ _ (h _) (h _)

lemma still_closed (h : ∀ θ, True' (b θ) c θ) : Closed (still b) c := fun θ x a => by
  rw [h θ x a]; simp [still, Claims.target, World.step]

lemma opens_cons (s : Step X A) (R) (θ : Θ) : θ ∈ opens b (s :: R) ↔ θ ∈ opens b R ∧ (b θ).step s.x s.a = s := by
  simp only [opens, mem_filter, mem_univ, true_and, List.forall_mem_cons]; exact and_comm

open Classical in
lemma mass_still : ∀ R θ, mass (still b) ρ R θ = if θ ∈ opens b R then ρ θ else 0
  | [], θ => by simp [mass, opens]
  | s :: R, θ => by
    have e : (∑ o, if (still b θ).step s.x s.a o = s then (still b θ).p s.x s.a o else 0) = if (b θ).step s.x s.a = s then 1 else 0 := by
      rw [Fintype.sum_unique]; rfl
    rw [mass, mass_still R θ, e]
    by_cases h1 : θ ∈ opens b R <;> by_cases h2 : (b θ).step s.x s.a = s <;> simp [opens_cons, h1, h2]

lemma even_nonneg (θ : Θ) : 0 ≤ even Θ θ := by unfold even; positivity
lemma even_sum [Nonempty Θ] : ∑ θ, even Θ θ = 1 := by simp [even]

lemma filter_opens (S : Finset Θ) [DecidablePred fun θ => θ ∈ S] : (univ.filter fun θ => θ ∈ S) = S := by ext; simp

lemma whole_even (R) : whole (still b) (even Θ) R = #(opens b R) * (Fintype.card Θ : ℝ)⁻¹ := by
  classical
  simp only [whole, mass_still, even]; rw [← sum_filter, sum_const, nsmul_eq_mul, filter_opens]

lemma opens_pos [Nonempty Θ] {R x} (h : Reach (still b) (even Θ) π x₀ R x) : 0 < #(opens b R) := by
  have := whole_pos even_sum h
  rw [whole_even] at this
  by_contra hc
  rw [show #(opens b R) = 0 by omega] at this; simp at this

open Classical in
lemma post_even [Nonempty Θ] (R) (θ) : post (still b) (even Θ) R θ = if θ ∈ opens b R then (#(opens b R) : ℝ)⁻¹ else 0 := by
  have hd : (Fintype.card Θ : ℝ) ≠ 0 := by simp
  rw [post, whole_even, mass_still]
  split_ifs with h
  · rw [even]; field_simp
  · simp

lemma post_mean [Nonempty Θ] (R) (f : Θ → ℝ) : ∑ θ, post (still b) (even Θ) R θ * f θ = (#(opens b R) : ℝ)⁻¹ * ∑ θ ∈ opens b R, f θ := by
  classical
  simp only [post_even, ite_mul, zero_mul]; rw [← sum_filter, mul_sum, filter_opens]

lemma unknown_even [Nonempty Θ] (R) : unknown (still b) (even Θ) R = Real.log #(opens b R) := by
  classical
  have : ∀ θ, Real.negMulLog (post (still b) (even Θ) R θ) = if θ ∈ opens b R then Real.negMulLog (#(opens b R) : ℝ)⁻¹ else 0 := fun θ => by rw [post_even]; split_ifs <;> simp
  rw [unknown, sum_congr rfl fun θ _ => this θ, ← sum_filter, sum_const, nsmul_eq_mul, filter_opens, Real.negMulLog, Real.log_inv]
  by_cases h : (#(opens b R) : ℝ) = 0
  · simp [h]
  · field_simp

lemma costs_even [Nonempty Θ] (R x a) : costs (still b) (even Θ) f R x a = (#(opens b R) : ℝ)⁻¹ * ∑ θ ∈ opens b R, f θ x a := post_mean R _

open Classical in
lemma tells_even [Nonempty Θ] (R x a) : tells (still b) (even Θ) R x a = Real.log #(opens b R) - (#(opens b R) : ℝ)⁻¹ * ∑ θ ∈ opens b R, Real.log #{θ' ∈ opens b R | (b θ').step x a = (b θ).step x a} := by
  rw [tells, unknown_even, post_mean]
  congr 2
  refine sum_congr rfl fun θ _ => ?_
  rw [Fintype.sum_unique, unknown_even]
  have : opens b ((still b θ).step x a default :: R) = (opens b R).filter fun θ' => (b θ').step x a = (b θ).step x a := by ext θ'; rw [opens_cons, mem_filter]; rfl
  rw [this]; exact one_mul _

/-- An act that comes out alike in all open worlds tells nothing. -/
lemma tells_alike [Nonempty Θ] {R x a} (hk : 0 < #(opens b R)) (h : ∀ θ ∈ opens b R, ∀ θ' ∈ opens b R, (b θ).step x a = (b θ').step x a) : tells (still b) (even Θ) R x a = 0 := by
  classical
  rw [tells_even, sum_congr rfl fun θ hθ => by rw [filter_true_of_mem fun θ' hθ' => h θ' hθ' θ hθ], sum_const, nsmul_eq_mul, ← mul_assoc, inv_mul_cancel₀ (by exact_mod_cast hk.ne'), one_mul, sub_self]

/-- One that comes out in at most `m` ways tells `log m` nats at most. -/
lemma tells_le [Nonempty Θ] {R x a} {m : ℕ} (hm : 1 ≤ m) (hk : 0 < #(opens b R)) (Z : Finset (Step X A)) (hZ : #Z ≤ m) (h : ∀ θ ∈ opens b R, (b θ).step x a ∈ Z) : tells (still b) (even Θ) R x a ≤ Real.log m := by
  classical
  rw [tells_even]
  set S := opens b R
  set n : Step X A → ℕ := fun s => #{θ' ∈ S | (b θ').step x a = s}
  have k0 : (0 : ℝ) < #S := by exact_mod_cast hk
  have m0 : (0 : ℝ) < m := by exact_mod_cast hm
  have n0 : ∀ θ ∈ S, (0 : ℝ) < n ((b θ).step x a) := fun θ hθ => Nat.cast_pos.2 (card_pos.2 ⟨θ, mem_filter.2 ⟨hθ, rfl⟩⟩)
  have one : ∀ θ ∈ S, Real.log #S - Real.log m - (#S / m * (n ((b θ).step x a) : ℝ)⁻¹ - 1) ≤ Real.log (n ((b θ).step x a)) := fun θ hθ => by
    have hn := n0 θ hθ
    have h1 := Real.log_le_sub_one_of_pos (by positivity : (0 : ℝ) < #S / m * (n ((b θ).step x a) : ℝ)⁻¹)
    rw [Real.log_mul (by positivity) (by positivity), Real.log_div k0.ne' m0.ne', Real.log_inv] at h1
    linarith
  have two : ∑ θ ∈ S, (n ((b θ).step x a) : ℝ)⁻¹ ≤ m := by
    rw [← sum_fiberwise_of_maps_to h]
    refine (sum_le_card_nsmul Z _ 1 fun s _ => ?_).trans (by rw [nsmul_eq_mul, mul_one]; exact_mod_cast hZ)
    rw [sum_congr rfl fun θ hθ => by rw [(mem_filter.1 hθ).2], sum_const, nsmul_eq_mul]
    exact mul_inv_le_one
  have three := sum_le_sum one
  simp only [sum_sub_distrib, sum_const, nsmul_eq_mul, ← mul_sum, mul_one] at three
  have four := mul_le_mul_of_nonneg_left two (div_nonneg k0.le m0.le)
  rw [div_mul_cancel₀ _ m0.ne'] at four
  have five := mul_le_mul_of_nonneg_left (by linarith : #S * Real.log #S - #S * Real.log m ≤ ∑ θ ∈ S, Real.log (n ((b θ).step x a))) (inv_nonneg.2 k0.le)
  rw [mul_sub, ← mul_assoc, ← mul_assoc, inv_mul_cancel₀ k0.ne', one_mul, one_mul] at five
  linarith
end Even

/-! ### Doors and questions, from both sides -/

section Ask
open NoChance (ask doors doors_v ask_true ask_spread ask_idle loss)
variable {K B : Type*} [DecidableEq Θ] {tell : K → Θ → B} {b₀ : B} {C : ℝ} (hD : 0 ≤ D) (hC : 0 ≤ C)

lemma idle_tells [Nonempty Θ] {R} (a : Θ ⊕ K) (hk : 0 < #(opens (ask D C tell b₀) R)) : tells (still (ask D C tell b₀)) (even Θ) R none a = 0 :=
  tells_alike hk fun θ _ θ' _ => (ask_idle none rfl a θ θ').1

lemma idle_costs [Nonempty Θ] (R) (a : Θ ⊕ K) : costs (still (ask D C tell b₀)) (even Θ) (gap (doors hD hC)) R none a = 0 := by
  rw [costs_even]; simp [gap, doors_v]; simp [doors]

lemma ask_costs [Nonempty Θ] {R} (y : B) (k : K) (hk : 0 < #(opens (ask D C tell b₀) R)) : costs (still (ask D C tell b₀)) (even Θ) (gap (doors hD hC)) R (some y) (.inr k) = C := by
  have k0 : (#(opens (ask D C tell b₀) R) : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  have e : ∀ θ : Θ, gap (doors (κ := K) hD hC) θ (some y) (.inr k) = C := fun θ => by rw [gap, doors_v]; simp [doors]
  rw [costs_even]; simp only [e]; rw [sum_const, nsmul_eq_mul, ← mul_assoc, inv_mul_cancel₀ k0, one_mul]

lemma door_costs [Nonempty Θ] (R) (y : B) (j : Θ) : costs (still (ask D C tell b₀)) (even Θ) (gap (doors hD hC)) R (some y) (.inl j) = (#(opens (ask D C tell b₀) R) : ℝ)⁻¹ * (#((opens (ask D C tell b₀) R).erase j) * D) := by
  have e : ∀ θ : Θ, gap (doors (κ := K) hD hC) θ (some y) (.inl j) = if θ ≠ j then D else 0 := fun θ => by
    rw [gap, doors_v]; by_cases h : θ = j
    · simp [doors, h]
    · simp [doors, h, Ne.symm h]
  rw [costs_even]; simp only [e]; rw [← sum_filter, sum_const, nsmul_eq_mul, show (opens (ask D C tell b₀) R).filter (fun θ => θ ≠ j) = (opens (ask D C tell b₀) R).erase j by ext θ; simp [and_comm]]

lemma door_step {y : B} {j θ : Θ} (h : θ ≠ j) : (ask D C tell b₀ θ).step (some y) (.inl j) = ⟨some y, .inl j, 0, none⟩ := by simp [ask, NoChance.Body.step, h.symm]

/-- A door never tells a nat for less than `D / (2 log 2)`: it costs half of `D` at least, or tells nothing. -/
lemma door_least [Nonempty Θ] {R} (y : B) (j : Θ) (hk : 0 < #(opens (ask D C tell b₀) R)) : (2 ≤ #(opens (ask D C tell b₀) R) → D / 2 ≤ costs (still (ask D C tell b₀)) (even Θ) (gap (doors hD hC)) R (some y) (.inl j)) ∧
    (#(opens (ask D C tell b₀) R) = 1 → tells (still (ask D C tell b₀)) (even Θ) R (some y) (.inl j) = 0) ∧ tells (still (ask D C tell b₀)) (even Θ) R (some y) (.inl j) ≤ Real.log 2 := by
  classical
  have k0 : (0 : ℝ) < #(opens (ask D C tell b₀) R) := by exact_mod_cast hk
  refine ⟨fun h2 => ?_, fun h1 => ?_, ?_⟩
  · rw [door_costs]
    have h3 : (#(opens (ask D C tell b₀) R) : ℝ) ≤ #((opens (ask D C tell b₀) R).erase j) + 1 := by have := pred_card_le_card_erase (s := opens (ask D C tell b₀) R) (a := j); exact_mod_cast (by omega : #(opens (ask D C tell b₀) R) ≤ #((opens (ask D C tell b₀) R).erase j) + 1)
    have h4 : (2 : ℝ) ≤ #(opens (ask D C tell b₀) R) := by exact_mod_cast h2
    rw [← div_eq_inv_mul, le_div_iff₀ k0]; nlinarith
  · obtain ⟨t, ht⟩ := card_eq_one.1 h1
    exact tells_alike hk fun θ hθ θ' hθ' => by rw [ht, mem_singleton] at hθ hθ'; rw [hθ, hθ']
  · refine tells_le one_le_two hk {(ask D C tell b₀ j).step (some y) (.inl j), ⟨some y, .inl j, 0, none⟩} card_le_two fun θ _ => ?_
    by_cases h : θ = j
    · simp [h]
    · simp [door_step h]

/-- **The least a nat can cost** with an even prior: a question of `|B|` answers tells `log |B|` at most, for `C`. So with every agent. -/
theorem ask_at_least [Nonempty Θ] [Fintype B] {κ : ℝ} (hκ : 0 ≤ κ) (h1 : κ * Real.log (Fintype.card B) ≤ C) (h2 : κ * (2 * Real.log 2) ≤ D) (x₀ : Option B) (π) :
    AtLeast (still (ask D C tell b₀)) (even Θ) (gap (doors hD hC)) x₀ κ π := fun R x hR => by
  classical
  have hk := opens_pos hR
  rcases x with _ | y
  · rw [idle_tells _ hk, idle_costs]; simp
  rcases π R (some y) with j | k
  · obtain ⟨a1, a2, a3⟩ := door_least hD hC y j hk
    rcases (by omega : #(opens (ask D C tell b₀) R) = 1 ∨ 2 ≤ #(opens (ask D C tell b₀) R)) with h | h
    · rw [a2 h, mul_zero]; exact sum_nonneg fun θ _ => mul_nonneg (post_nonneg even_nonneg R θ) (gap_nonneg θ _ _)
    · linarith [a1 h, mul_le_mul_of_nonneg_left a3 hκ]
  · rw [ask_costs hD hC y k hk]
    have : Nonempty B := ⟨y⟩
    refine le_trans (mul_le_mul_of_nonneg_left (tells_le Fintype.card_pos hk (univ.image fun z => ⟨some y, .inr k, -C, some z⟩) card_image_le fun θ _ => by simp [ask, NoChance.Body.step]) hκ) h1

/-- With an even prior all nats are needed. -/
theorem ask_needed [Nonempty Θ] {δ : ℝ} (hδ : 0 ≤ δ) (h1 : δ * Real.log (Fintype.card Θ) ≤ C) (h2 : δ * Real.log (Fintype.card Θ) ≤ D / 2) (x₀ : Option B) (π) :
    Needed (still (ask D C tell b₀)) (even Θ) (gap (doors hD hC)) x₀ δ 0 2 π := by
  refine needed_of_act (Idle := fun x => x = none) (gap_nonneg (c := doors hD hC)) even_nonneg even_sum hδ (fun R x hR hx => ?_) fun R x hR hx => ?_
  · subst hx; exact ⟨(idle_tells _ (opens_pos hR)).le, fun θ _ => (ask_idle (D := D) (C := C) (tell := tell) (b₀ := b₀) none rfl (π R none) θ θ).2⟩
  · have hk := opens_pos hR
    obtain ⟨y, rfl⟩ := Option.ne_none_iff_exists'.1 hx
    have k0 : (0 : ℝ) < #(opens (ask D C tell b₀) R) := by exact_mod_cast hk
    have h3 : δ * Real.log #(opens (ask D C tell b₀) R) ≤ δ * Real.log (Fintype.card Θ) := mul_le_mul_of_nonneg_left (Real.log_le_log k0 (Nat.cast_le.2 (card_le_univ _))) hδ
    rw [unknown_even]
    rcases π R (some y) with j | k
    · rcases (by omega : #(opens (ask D C tell b₀) R) = 1 ∨ 2 ≤ #(opens (ask D C tell b₀) R)) with h | h
      · rw [h]; simp only [Nat.cast_one, Real.log_one, mul_zero]; exact sum_nonneg fun θ _ => mul_nonneg (post_nonneg even_nonneg R θ) (gap_nonneg θ _ _)
      · linarith [(door_least hD hC (tell := tell) (b₀ := b₀) y j hk).1 h]
    · rw [ask_costs hD hC y k hk]; linarith
end Ask

section Bits
open NoChance (ask doors doors_v ask_true ask_spread loss)
variable {n : ℕ} {B : Type*} [Fintype B] [DecidableEq B] [Nonempty B] {b₀ : B} {C : ℝ} (hD : 0 ≤ D) (hC : 0 ≤ C)

/-- The right door has `n` letters. Question `k` tells the `k`-th. -/
abbrev letters (D C : ℝ) (b₀ : B) : (Fin n → B) → NoChance.Body (Option B) ((Fin n → B) ⊕ Fin n) := ask D C (fun k θ => θ k) b₀

open Classical in
/-- Ask for each letter, then take a door that may be right. -/
noncomputable def reader (D C : ℝ) (b₀ : B) (R : List (Step (Option B) ((Fin n → B) ⊕ Fin n))) (_ : Option B) : (Fin n → B) ⊕ Fin n :=
  if h : R.length < n then .inr ⟨R.length, h⟩ else .inl (if h : (opens (letters D C b₀) R).Nonempty then h.choose else fun _ => b₀)

lemma reader_knows : ∀ R x, Reach (still (letters D C b₀)) (even (Fin n → B)) (reader D C b₀) (some b₀) R x → x ≠ none ∧
    (∀ θ ∈ opens (letters D C b₀) R, ∀ θ', (∀ i : Fin n, (i : ℕ) < R.length → θ i = θ' i) ↔ θ' ∈ opens (letters D C b₀) R)
  | [], x, h => by rw [show x = some b₀ from h]; simp [opens]
  | s :: R, x, h => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    obtain ⟨k1, k2⟩ := reader_knows R s.x h1
    obtain ⟨y, hy⟩ := Option.ne_none_iff_exists'.1 k1
    have hne : (opens (letters D C b₀) (s :: R)).Nonempty := card_pos.1 (by
      rw [whole_even] at h4; by_contra hc; rw [show #(opens (letters D C b₀) (s :: R)) = 0 by omega] at h4; simp at h4)
    obtain ⟨t, ht⟩ := hne
    have ht' := (opens_cons s R t).1 ht
    by_cases hn : R.length < n
    · have ha : s.a = .inr ⟨R.length, hn⟩ := by rw [h2, reader, dite_eq_left hn]
      have st : ∀ θ, (letters D C b₀ θ).step s.x s.a = ⟨some y, .inr ⟨R.length, hn⟩, -C, some (θ ⟨R.length, hn⟩)⟩ := fun θ => by rw [ha, hy]; simp [ask, NoChance.Body.step]
      have mem : ∀ θ, θ ∈ opens (letters D C b₀) (s :: R) ↔ θ ∈ opens (letters D C b₀) R ∧ θ ⟨R.length, hn⟩ = t ⟨R.length, hn⟩ := fun θ => by
        have e : (letters D C b₀ θ).step s.x s.a = s ↔ (letters D C b₀ θ).step s.x s.a = (letters D C b₀ t).step s.x s.a := by rw [ht'.2]
        rw [opens_cons, e, st, st]; simp
      refine ⟨by rw [h3, ← ht'.2, st]; simp, fun θ hθ θ' => ?_⟩
      have hθ' := (mem θ).1 hθ
      rw [mem θ']
      constructor
      · intro h
        exact ⟨(k2 θ hθ'.1 θ').1 fun i hi => h i (by simp only [List.length_cons]; omega), (h ⟨R.length, hn⟩ (by simp)).symm.trans hθ'.2⟩
      · rintro ⟨h, h'⟩ i hi
        rcases Nat.lt_succ_iff_lt_or_eq.1 (by simpa using hi : (i : ℕ) < R.length + 1) with hi | hi
        · exact (k2 θ hθ'.1 θ').2 h i hi
        · rw [show i = ⟨R.length, hn⟩ from Fin.ext hi, hθ'.2, h']
    · have one : ∀ θ ∈ opens (letters D C b₀) R, θ = t := fun θ hθ => funext fun i => (k2 θ hθ t).2 ht'.1 i (by omega)
      have hne : (opens (letters D C b₀) R).Nonempty := ⟨t, ht'.1⟩
      have ha : s.a = .inl t := by rw [h2, reader, dite_eq_right hn, dite_eq_left hne, one _ hne.choose_spec]
      have st : s.y = some y := by rw [← ht'.2, ha, hy]; simp [ask, NoChance.Body.step]
      refine ⟨by rw [h3, st]; simp, fun θ hθ θ' => ?_⟩
      have hθ' := one θ ((opens_cons s R θ).1 hθ).1
      rw [hθ']
      constructor
      · intro h; rw [← (funext fun i => h i (by simp only [List.length_cons]; omega) : t = θ')]; exact ht
      · intro h i _; rw [one θ' ((opens_cons s R θ').1 h).1]

/-- **The reader pays `C / log |B|` for a nat, at every act**: each question tells all that `C` can buy. -/
theorem reader_at_most (hb : 2 ≤ Fintype.card B) : AtMost (still (letters D C b₀)) (even (Fin n → B)) (gap (doors hD hC)) (some b₀) (C / Real.log (Fintype.card B)) (fun _ _ => 0) (reader D C b₀) := fun R x hR => by
  have hk := opens_pos hR
  obtain ⟨k1, k2⟩ := reader_knows R x hR
  obtain ⟨y, rfl⟩ := Option.ne_none_iff_exists'.1 k1
  obtain ⟨t, ht⟩ := card_pos.1 hk
  set S := opens (letters D C b₀) R with hS
  have k0 : (0 : ℝ) < #S := by exact_mod_cast hk
  have b0 : (2 : ℝ) ≤ Fintype.card B := by exact_mod_cast hb
  have lb : 0 < Real.log (Fintype.card B) := Real.log_pos (by linarith)
  rw [add_zero]
  by_cases hn : R.length < n
  · rw [show reader D C b₀ R (some y) = .inr ⟨R.length, hn⟩ by rw [reader, dite_eq_left hn], ask_costs hD hC y _ hk]
    set q : Fin n := ⟨R.length, hn⟩ with hq
    have le : ∀ z z' : B, #{θ ∈ S | θ q = z} ≤ #{θ ∈ S | θ q = z'} := fun z z' => by
      refine card_le_card_of_injOn (fun θ => Function.update θ q z') (fun θ hθ => ?_) fun θ hθ θ' hθ' h => ?_
      · have h1 := mem_filter.1 (mem_coe.1 hθ)
        refine mem_coe.2 (mem_filter.2 ⟨(k2 θ h1.1 _).1 fun i hi => ?_, by simp⟩)
        have ne : i ≠ q := fun e => by rw [e, hq] at hi; exact lt_irrefl _ hi
        exact (Function.update_of_ne ne z' θ).symm
      · have h1 := (mem_filter.1 (mem_coe.1 hθ)).2
        have h2 := (mem_filter.1 (mem_coe.1 hθ')).2
        funext i
        by_cases hi : i = q
        · rw [hi, h1, h2]
        · have := congrFun h i; simpa [Function.update_of_ne hi] using this
    have cls : ∀ θ : Fin n → B, #S = Fintype.card B * #{θ' ∈ S | θ' q = θ q} := fun θ => by
      rw [card_eq_sum_card_fiberwise (f := fun θ : Fin n → B => θ q) (t := univ) (fun _ _ => by simp), sum_congr rfl fun z _ => le_antisymm (le z (θ q)) (le (θ q) z), sum_const, smul_eq_mul, card_univ]
    have e : tells (still (letters D C b₀)) (even (Fin n → B)) R (some y) (.inr q) = Real.log (Fintype.card B) := by
      classical
      rw [tells_even]
      have : ∀ θ ∈ S, Real.log #{θ' ∈ S | (letters D C b₀ θ').step (some y) (.inr q) = (letters D C b₀ θ).step (some y) (.inr q)} = Real.log #S - Real.log (Fintype.card B) := fun θ hθ => by
        have h1 : (S.filter fun θ' => (letters D C b₀ θ').step (some y) (.inr q) = (letters D C b₀ θ).step (some y) (.inr q)) = S.filter fun θ' => θ' q = θ q := by ext θ'; simp [ask, NoChance.Body.step]
        have h2 : (0 : ℝ) < #{θ' ∈ S | θ' q = θ q} := Nat.cast_pos.2 (card_pos.2 ⟨θ, mem_filter.2 ⟨hθ, rfl⟩⟩)
        rw [h1]
        have h3 : (#S : ℝ) = Fintype.card B * #{θ' ∈ S | θ' q = θ q} := by exact_mod_cast cls θ
        rw [h3, Real.log_mul (by positivity) h2.ne']; ring
      rw [sum_congr rfl this, sum_const, nsmul_eq_mul, ← mul_assoc, inv_mul_cancel₀ k0.ne']; ring
    rw [e, div_mul_cancel₀ _ lb.ne']
  · have one : ∀ θ ∈ S, θ = t := fun θ hθ => funext fun i => (k2 θ hθ t).2 ht i (by omega)
    have hne : S.Nonempty := ⟨t, ht⟩
    have hS1 : S = {t} := eq_singleton_iff_unique_mem.2 ⟨ht, one⟩
    rw [show reader D C b₀ R (some y) = .inl t by rw [reader, dite_eq_right hn, dite_eq_left hne, one _ hne.choose_spec], door_costs, (door_least hD hC (tell := fun k θ => θ k) (b₀ := b₀) y t hk).2.1 (by rw [← hS, hS1, card_singleton]), ← hS, hS1]
    simp

/-- **From both sides.** `|B|^n` doors, any of them as likely; a question tells one of `n` letters and costs `C`, not dear beside the doors. Paying `C / log |B|` a nat is to lose `C n`, and any agent, lots and all, loses as much but for a spread and a part that goes to nought as `K` grows. `n = 1` is the one question that tells all. -/
theorem letters_both (hC0 : 0 < C) (hCD : C * (2 * Real.log 2) ≤ D * Real.log (Fintype.card B)) (hb : 2 ≤ Fintype.card B) (hn : 1 ≤ n) {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1)
    (π : Ω → List (Step (Option B) ((Fin n → B) ⊕ Fin n)) → Option B → (Fin n → B) ⊕ Fin n) {K N : ℕ} (hK : 1 ≤ K) (hN : 2 * K ≤ N) :
    ∑ θ, even (Fin n → B) θ * loss (letters D C b₀) (doors hD hC) (reader D C b₀) (some b₀) N θ ≤ C * n + D ∧
    C * n ≤ (1 + C * n / (min C (D / 2) * K)) * (∑ z, μ z * ∑ θ, even (Fin n → B) θ * loss (letters D C b₀) (doors hD hC) (π z) (some b₀) N θ + D) := by
  have b0 : (2 : ℝ) ≤ Fintype.card B := by exact_mod_cast hb
  have lb : 0 < Real.log (Fintype.card B) := Real.log_pos (by linarith)
  have l2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  have K0 : (0 : ℝ) < K := by exact_mod_cast hK
  have D0 : 0 < D := by by_contra h; nlinarith [mul_pos hC0 l2, mul_nonneg hD lb.le]
  have m0 : 0 < min C (D / 2) := lt_min hC0 (by linarith)
  have hun : unknown (still (letters D C b₀)) (even (Fin n → B)) [] = n * Real.log (Fintype.card B) := by rw [unknown_even]; simp [opens]
  have hcl := still_closed (b := letters (n := n) D C b₀) (c := doors hD hC) (ask_true hD hC)
  have lossy := fun π => short_eq (x₀ := some b₀) (π := π) hcl (ask_spread hD hC) even_nonneg even_sum N
  simp only [← short_still]
  constructor
  · have h1 := at_most even_nonneg even_sum (reader_at_most (n := n) (b₀ := b₀) hD hC hb) N
    have h2 : 0 ≤ bar (still (letters D C b₀)) (even (Fin n → B)) (reader D C b₀) (some b₀) (fun _ R => unknown (still (letters D C b₀)) (even (Fin n → B)) R) N :=
      le_trans (le_of_eq (bar_const even_sum 0 N).symm) (bar_mono even_nonneg (fun _ R => unknown_nonneg even_nonneg R) N)
    have h3 : bar (still (letters D C b₀)) (even (Fin n → B)) (reader D C b₀) (some b₀) (fun _ => along fun _ _ => (0 : ℝ)) N = 0 := by
      have : (fun _ : Fin n → B => along fun (_ : List (Step (Option B) ((Fin n → B) ⊕ Fin n))) (_ : Step (Option B) ((Fin n → B) ⊕ Fin n)) => (0 : ℝ)) = fun _ _ => 0 := by
        funext _ R; induction R with
        | nil => rfl
        | cons s R ih => simp only [along, ih, add_zero]
      rw [this, bar_const even_sum]
    rw [h3, hun, mul_sub, show C / Real.log (Fintype.card B) * (n * Real.log (Fintype.card B)) = C * n by field_simp] at h1
    linarith [(abs_le.1 (lossy (reader D C b₀))).2, mul_nonneg (div_nonneg hC lb.le) h2]
  · have one : ∀ z, C * n ≤ (1 + C * n / (min C (D / 2) * K)) * (short (still (letters D C b₀)) (even (Fin n → B)) (doors hD hC) (π z) (some b₀) N + D) := fun z => by
      have hd : Real.log (Fintype.card (Fin n → B)) = n * Real.log (Fintype.card B) := by simp
      have h1 := must_lose (κ := C / Real.log (Fintype.card B)) (δ := min C (D / 2) / (n * Real.log (Fintype.card B))) (h := 0) (gap_nonneg (c := doors hD hC)) even_nonneg even_sum (by positivity) (by positivity) hK hN
        (ask_at_least (tell := fun k θ => θ k) (b₀ := b₀) hD hC (by positivity) (by rw [div_mul_cancel₀ _ lb.ne']) (by rw [div_mul_eq_mul_div, div_le_iff₀ lb]; exact hCD) (some b₀) (π z))
        (ask_needed hD hC (by positivity) (by rw [hd, div_mul_cancel₀ _ (by positivity)]; exact min_le_left _ _) (by rw [hd, div_mul_cancel₀ _ (by positivity)]; exact min_le_right _ _) (some b₀) (π z))
      rw [hun, sub_zero, show C / Real.log (Fintype.card B) * (n * Real.log (Fintype.card B)) = C * n by field_simp,
        show C / Real.log (Fintype.card B) / (min C (D / 2) / (n * Real.log (Fintype.card B)) * K) = C * n / (min C (D / 2) * K) by field_simp] at h1
      exact h1.trans (mul_le_mul_of_nonneg_left (by linarith [(abs_le.1 (lossy (π z))).1]) (by positivity))
    have := sum_le_sum fun z (_ : z ∈ univ) => mul_le_mul_of_nonneg_left (one z) (hμ z)
    rw [← sum_mul, hμ1, one_mul] at this
    refine this.trans (le_of_eq ?_)
    set q := 1 + C * n / (min C (D / 2) * K)
    have e : ∀ z, μ z * (q * (short (still (letters D C b₀)) (even (Fin n → B)) (doors hD hC) (π z) (some b₀) N + D)) = q * (μ z * short (still (letters D C b₀)) (even (Fin n → B)) (doors hD hC) (π z) (some b₀) N) + q * D * μ z := fun z => by ring
    rw [sum_congr rfl fun z _ => e z, sum_add_distrib, ← mul_sum, ← mul_sum, hμ1]; ring
end Bits

/-! ### Doors alone: the two sides far apart -/

section Doors
open NoChance (ask doors ask_true ask_spread loss Falling ask_dear everyone_loses)
variable [DecidableEq Θ] [Nonempty Θ]

/-- Doors and nothing to ask. -/
abbrev plain (Θ : Type*) [DecidableEq Θ] (D : ℝ) : Θ → NoChance.Body (Option Unit) (Θ ⊕ Empty) := ask D D (fun k _ => k.elim) ()

open Classical in
/-- Open a door that may be right. -/
noncomputable def eager (D : ℝ) (R : List (Step (Option Unit) (Θ ⊕ Empty))) (_ : Option Unit) : Θ ⊕ Empty := .inl (if h : (opens (plain Θ D) R).Nonempty then h.choose else Classical.arbitrary Θ)

lemma eager_open {R : List (Step (Option Unit) (Θ ⊕ Empty))} (h : 0 < #(opens (plain Θ D) R)) (x) : ∃ j ∈ opens (plain Θ D) R, eager D R x = .inl j :=
  ⟨_, (card_pos.1 h).choose_spec, by rw [eager, dite_eq_left (card_pos.1 h)]⟩

lemma log_chord {k d : ℕ} (hk : 1 ≤ k) (hkd : k ≤ d) (hd : 2 ≤ d) : ((k : ℝ) - 1) * Real.log d ≤ (d - 1) * Real.log k := by
  have k1 : (1 : ℝ) ≤ k := by exact_mod_cast hk
  have kd : (k : ℝ) ≤ d := by exact_mod_cast hkd
  have d2 : (2 : ℝ) ≤ d := by exact_mod_cast hd
  have d1 : (0 : ℝ) < d - 1 := by linarith
  have h := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 (by linarith : (0 : ℝ) < d)) (div_nonneg (by linarith : (0 : ℝ) ≤ d - k) d1.le) (div_nonneg (by linarith : (0 : ℝ) ≤ k - 1) d1.le) (by field_simp; ring)
  simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add, mul_one] at h
  rw [show ((d : ℝ) - k) / (d - 1) + (k - 1) / (d - 1) * d = k by field_simp; ring, div_mul_eq_mul_div, div_le_iff₀ d1] at h
  linarith

/-- Who opens doors that may be right pays at most `D (d - 1) / log d` a nat, the price of the first. -/
theorem eager_at_most (hD : 0 ≤ D) (hd : 2 ≤ Fintype.card Θ) : AtMost (still (plain Θ D)) (even Θ) (gap (doors hD hD)) (some ()) (D * (Fintype.card Θ - 1) / Real.log (Fintype.card Θ)) (fun _ _ => 0) (eager D) := fun R x hR => by
  classical
  have hk := opens_pos hR
  rw [add_zero]
  rcases x with _ | y
  · rw [idle_tells _ hk, idle_costs, mul_zero]
  obtain ⟨j, hj, e⟩ := eager_open hk (some y)
  rw [e, door_costs]
  set S := opens (plain Θ D) R with hS
  have k0 : (0 : ℝ) < #S := by exact_mod_cast hk
  have ld : 0 < Real.log (Fintype.card Θ) := Real.log_pos (by exact_mod_cast hd)
  have d2 : (2 : ℝ) ≤ Fintype.card Θ := by exact_mod_cast hd
  have ce : (#(S.erase j) : ℝ) = #S - 1 := by rw [card_erase_of_mem hj, Nat.cast_sub hk, Nat.cast_one]
  have low : (#S : ℝ)⁻¹ * Real.log #S ≤ tells (still (plain Θ D)) (even Θ) R (some y) (.inl j) := by
    rw [tells_even, ← hS]
    have h1 : ∑ θ ∈ S, Real.log #{θ' ∈ S | (plain Θ D θ').step (some y) (.inl j) = (plain Θ D θ).step (some y) (.inl j)} ≤ ∑ θ ∈ S, if θ = j then 0 else Real.log #S := by
      refine sum_le_sum fun θ hθ => ?_
      split_ifs with h
      · have : (S.filter fun θ' => (plain Θ D θ').step (some y) (.inl j) = (plain Θ D θ).step (some y) (.inl j)) = {j} := by
          ext θ'; rw [mem_filter, mem_singleton]
          constructor
          · rintro ⟨-, h'⟩; by_contra hc
            rw [door_step hc, h] at h'; simp [ask, NoChance.Body.step] at h'
          · rintro rfl; exact ⟨hj, by rw [h]⟩
        rw [this]; simp
      · exact Real.log_le_log (Nat.cast_pos.2 (card_pos.2 ⟨θ, mem_filter.2 ⟨hθ, rfl⟩⟩)) (Nat.cast_le.2 (card_filter_le _ _))
    have h2 : ∑ θ ∈ S, (if θ = j then 0 else Real.log #S) = (#S - 1) * Real.log #S := by
      rw [← sum_erase_add _ _ hj, sum_congr rfl fun θ hθ => ite_eq_right (mem_erase.1 hθ).1, sum_const, nsmul_eq_mul, ce]; simp
    have h3 := mul_le_mul_of_nonneg_left (h1.trans h2.le) (inv_nonneg.2 k0.le)
    have h4 : (#S : ℝ)⁻¹ * ((#S - 1) * Real.log #S) = Real.log #S - (#S : ℝ)⁻¹ * Real.log #S := by field_simp
    linarith
  refine le_trans ?_ (mul_le_mul_of_nonneg_left low (div_nonneg (mul_nonneg hD (by linarith)) ld.le))
  have h := mul_le_mul_of_nonneg_left (log_chord hk (card_le_univ S) hd) hD
  rw [ce, div_mul_eq_mul_div, le_div_iff₀ ld]
  have := mul_le_mul_of_nonneg_left h (inv_nonneg.2 k0.le)
  linarith

/-- It may come down to any number of doors. -/
lemma eager_reach (hD : 0 ≤ D) : ∀ m, m < Fintype.card Θ → ∃ R, Reach (still (plain Θ D)) (even Θ) (eager D) (some ()) R (some ()) ∧ #(opens (plain Θ D) R) = Fintype.card Θ - m
  | 0, _ => ⟨[], rfl, by simp [opens]⟩
  | m + 1, hm => by
    classical
    obtain ⟨R, hR, hc⟩ := eager_reach hD m (by omega)
    obtain ⟨j, hj, e⟩ := eager_open (opens_pos hR) (some ())
    set S := opens (plain Θ D) R with hS
    let s : Step (Option Unit) (Θ ⊕ Empty) := ⟨some (), .inl j, 0, none⟩
    have h1 : opens (plain Θ D) (s :: R) = S.erase j := by
      ext θ; rw [opens_cons, mem_erase, and_comm]
      refine and_congr_left fun _ => ⟨fun h hc => ?_, fun h => door_step h⟩
      subst hc; simp [s, ask, NoChance.Body.step] at h
    let a := eager D (s :: R) none
    let s' : Step (Option Unit) (Θ ⊕ Empty) := ⟨none, a, -D, some ()⟩
    have h2 : opens (plain Θ D) (s' :: s :: R) = S.erase j := by
      ext θ; rw [opens_cons, h1]
      exact and_iff_left (by simp only [s', ask, NoChance.Body.step])
    have hc' : #(S.erase j) = Fintype.card Θ - (m + 1) := by rw [card_erase_of_mem hj, hc]; omega
    have pos : ∀ R', opens (plain Θ D) R' = S.erase j → 0 < whole (still (plain Θ D)) (even Θ) R' := fun R' h => by
      rw [whole_even, h, hc']; have : 0 < Fintype.card Θ - (m + 1) := by omega
      have h0 : (0 : ℝ) < Fintype.card Θ := by exact_mod_cast Fintype.card_pos
      positivity
    exact ⟨s' :: s :: R, ⟨⟨hR, e.symm, rfl, pos _ h1⟩, rfl, rfl, pos _ h2⟩, by rw [h2, hc']⟩

/-- **On the doors the sandwich is loose by nature.** `d ≥ 2` doors, even prior.
From above nats are worth something: `D (d - 1)` for who opens doors that may be right, twice what every agent must lose. From below next to nothing: the last door but one tells a nat for `D / (2 log 2)`, so no price that holds for this agent's every act gives more than `D log₂ d / 2`. -/
theorem doors_loose (hD : 0 < D) (hd : 2 ≤ Fintype.card Θ) {N : ℕ} (hN : 2 * Fintype.card Θ ≤ N) :
    ∑ θ, even Θ θ * loss (plain Θ D) (doors hD.le hD.le) (eager D) (some ()) N θ ≤ D * (Fintype.card Θ - 1) + D ∧
    (∀ π, D * ((Fintype.card Θ - 1) / 2) - D ≤ ∑ θ, even Θ θ * loss (plain Θ D) (doors hD.le hD.le) π (some ()) N θ) ∧
    ∀ κ, AtLeast (still (plain Θ D)) (even Θ) (gap (doors hD.le hD.le)) (some ()) κ (eager D) → κ * unknown (still (plain Θ D)) (even Θ) [] ≤ D * (Real.log (Fintype.card Θ) / Real.log 2) / 2 := by
  classical
  have hun : unknown (still (plain Θ D)) (even Θ) [] = Real.log (Fintype.card Θ) := by rw [unknown_even]; simp [opens]
  have ld : 0 < Real.log (Fintype.card Θ) := Real.log_pos (by exact_mod_cast hd)
  have l2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have d2 : (2 : ℝ) ≤ Fintype.card Θ := by exact_mod_cast hd
  refine ⟨?_, fun π => ?_, fun κ h => ?_⟩
  · have h1 := at_most even_nonneg even_sum (eager_at_most hD.le hd) N
    have h2 : 0 ≤ bar (still (plain Θ D)) (even Θ) (eager D) (some ()) (fun _ R => unknown (still (plain Θ D)) (even Θ) R) N :=
      le_trans (le_of_eq (bar_const even_sum 0 N).symm) (bar_mono even_nonneg (fun _ R => unknown_nonneg even_nonneg R) N)
    have h3 : bar (still (plain Θ D)) (even Θ) (eager D) (some ()) (fun _ => along fun _ _ => (0 : ℝ)) N = 0 := by
      have : (fun _ : Θ => along fun (_ : List (Step (Option Unit) (Θ ⊕ Empty))) (_ : Step (Option Unit) (Θ ⊕ Empty)) => (0 : ℝ)) = fun _ _ => 0 := by
        funext _ R; induction R with
        | nil => rfl
        | cons s R ih => simp only [along, ih, add_zero]
      rw [this, bar_const even_sum]
    rw [h3, hun, mul_sub, div_mul_cancel₀ _ ld.ne'] at h1
    have h4 := (abs_le.1 (short_eq (x₀ := some ()) (π := eager D) (still_closed (b := plain Θ D) (c := doors hD.le hD.le) (ask_true hD.le hD.le)) (ask_spread hD.le hD.le) even_nonneg even_sum N)).2
    rw [← short_still]
    linarith [mul_nonneg (div_nonneg (mul_nonneg hD.le (by linarith : (0 : ℝ) ≤ Fintype.card Θ - 1)) ld.le) h2]
  · have h := everyone_loses (Ω := Unit) (μ := fun _ => 1) (fun _ => zero_le_one) (by simp) (π := fun _ => π) hD.le le_rfl
      (fun _ => ask_dear (b₀ := ()) (tell := fun (k : Empty) (_ : Θ) => k.elim) (m := 1) hD.le hD.le hD.le le_rfl le_rfl (by simp) (fun k => k.elim) (some ()) π) (ask_true hD.le hD.le) (ask_spread hD.le hD.le) hN even_nonneg even_sum (e := Fintype.equivFin Θ) (fun _ _ _ => le_rfl)
    have e : ∑ θ, even Θ θ * (((Fintype.equivFin Θ θ : Fin _) : ℕ) : ℝ) = (Fintype.card Θ - 1) / 2 := by
      unfold even
      rw [← mul_sum, Equiv.sum_comp (Fintype.equivFin Θ) fun i => ((i : ℕ) : ℝ), Fin.sum_univ_eq_sum_range fun i => (i : ℝ)]
      have g := sum_range_id_mul_two (Fintype.card Θ)
      have g' : (∑ i ∈ range (Fintype.card Θ), (i : ℝ)) * 2 = Fintype.card Θ * (Fintype.card Θ - 1) := by
        have := congrArg (Nat.cast (R := ℝ)) g
        push_cast [Nat.cast_sub (by omega : 1 ≤ Fintype.card Θ)] at this; exact this
      have : (Fintype.card Θ : ℝ) ≠ 0 := by positivity
      field_simp; linarith
    rw [e] at h; simpa using h
  · obtain ⟨R, hR, hc⟩ := eager_reach (Θ := Θ) hD.le (Fintype.card Θ - 2) (by omega)
    have hk := opens_pos hR
    obtain ⟨j, hj, e⟩ := eager_open hk (some ())
    have h1 := h R _ hR
    rw [e, door_costs] at h1
    rw [show Fintype.card Θ - (Fintype.card Θ - 2) = 2 by omega] at hc
    have hS : ∀ θ ∈ opens (plain Θ D) R, #{θ' ∈ opens (plain Θ D) R | (plain Θ D θ').step (some ()) (.inl j) = (plain Θ D θ).step (some ()) (.inl j)} = 1 := fun θ hθ => by
      refine card_eq_one.2 ⟨θ, ?_⟩
      obtain ⟨u, v, huv, hS⟩ := card_eq_two.1 hc
      have ne : ∀ θ', θ' ≠ j → (plain Θ D j).step (some ()) (.inl j) ≠ (plain Θ D θ').step (some ()) (.inl j) := fun θ' h' h'' => by rw [door_step h'] at h''; simp [ask, NoChance.Body.step] at h''
      ext θ'; rw [mem_filter, mem_singleton]
      refine ⟨fun ⟨h1, h2⟩ => ?_, fun h => by rw [h]; exact ⟨hθ, rfl⟩⟩
      by_contra hc'
      rw [hS] at h1 hθ hj
      simp only [mem_insert, mem_singleton] at h1 hθ hj
      rcases h1 with rfl | rfl <;> rcases hθ with rfl | rfl <;> rcases hj with rfl | rfl <;> first | exact hc' rfl | exact ne _ huv h2.symm | exact ne _ huv.symm h2.symm | exact ne _ huv h2 | exact ne _ huv.symm h2
    rw [tells_even, sum_congr rfl fun θ hθ => by rw [hS θ hθ], hc, card_erase_of_mem hj, hc] at h1
    norm_num at h1
    rw [hun, mul_div_assoc', le_div_iff₀ two_pos, le_div_iff₀ l2]
    have := mul_le_mul_of_nonneg_right h1 ld.le
    nlinarith
end Doors

/-! ### Moves -/

section Moves
open NoChance (Body True')
variable {X A : Type*} [Fintype X] [DecidableEq X] [Nonempty X] (go : X → A → X)

/-- Food in one unknown place of a known map: coming there, or staying, pays 1. A row is one such map. -/
def food (θ : X) : Body X A := ⟨fun x a => if go x a = θ then 1 else 0, go⟩

variable {go} {c : Claims X A X}

lemma food_dues (hrate : ∀ θ, c.rate θ = 1) (θ x a) : dues (still (food go)) c θ x a = if θ ≠ go x a then 1 else 0 := by
  simp only [dues, still, food, Fintype.sum_unique, hrate, one_mul]
  by_cases h : go x a = θ
  · simp [h]
  · simp [h, Ne.symm h]

lemma food_costs (hrate : ∀ θ, c.rate θ = 1) (R x a) : costs (still (food go)) (even X) (dues (still (food go)) c) R x a = (#(opens (food go) R) : ℝ)⁻¹ * #((opens (food go) R).erase (go x a)) := by
  rw [costs_even]; simp only [food_dues hrate]
  rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one, show (opens (food go) R).filter (fun θ => θ ≠ go x a) = (opens (food go) R).erase (go x a) by ext θ; simp [and_comm]]

lemma food_least (hrate : ∀ θ, c.rate θ = 1) {R : List (Step X A)} (hk : 0 < #(opens (food go) R)) (x a) (h2 : 2 ≤ #(opens (food go) R)) : 1 / 2 ≤ costs (still (food go)) (even X) (dues (still (food go)) c) R x a := by
  have k0 : (0 : ℝ) < #(opens (food go) R) := by exact_mod_cast hk
  rw [food_costs hrate]
  have h3 : (#(opens (food go) R) : ℝ) ≤ #((opens (food go) R).erase (go x a)) + 1 := by have := pred_card_le_card_erase (s := opens (food go) R) (a := go x a); exact_mod_cast (by omega : #(opens (food go) R) ≤ #((opens (food go) R).erase (go x a)) + 1)
  have h4 : (2 : ℝ) ≤ #(opens (food go) R) := by exact_mod_cast h2
  rw [← div_eq_inv_mul, le_div_iff₀ k0]; linarith

lemma dues_nonneg (hrate : ∀ θ, c.rate θ = 1) (θ x a) : 0 ≤ dues (still (food go)) c θ x a := by rw [food_dues hrate]; split_ifs <;> norm_num

/-- **On any map**, each act has a price for nats once a step costs a step (`dues`). Every agent loses about `log₂ d / 2` for `d` places, a spread less: true, and as weak as for the doors, where the rank gives `(d - 1) / 2`. -/
theorem moves_lose (hrate : ∀ θ, c.rate θ = 1) (h0 : ∀ θ, True' (food go θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hd : 2 ≤ Fintype.card X) (π : List (Step X A) → X → A) (x₀ : X) {K N : ℕ} (hK : 1 ≤ K) (hN : 2 * K ≤ N) :
    Real.log (Fintype.card X) / (2 * Real.log 2) ≤ (1 + Real.log (Fintype.card X) / (Real.log 2 * K)) * (∑ θ, even X θ * NoChance.loss (food go) c π x₀ N θ + D) := by
  have ld : 0 < Real.log (Fintype.card X) := Real.log_pos (by exact_mod_cast hd)
  have l2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have K0 : (0 : ℝ) < K := by exact_mod_cast hK
  have hun : unknown (still (food go)) (even X) [] = Real.log (Fintype.card X) := by rw [unknown_even]; simp [opens]
  have pos : ∀ R x a, 0 ≤ costs (still (food go)) (even X) (dues (still (food go)) c) R x a := fun R x a => sum_nonneg fun θ _ => mul_nonneg (post_nonneg even_nonneg R θ) (dues_nonneg hrate θ _ _)
  have h1 : AtLeast (still (food go)) (even X) (dues (still (food go)) c) x₀ (1 / (2 * Real.log 2)) π := fun R x hR => by
    classical
    have hk := opens_pos hR
    rcases (by omega : #(opens (food go) R) = 1 ∨ 2 ≤ #(opens (food go) R)) with h | h
    · obtain ⟨t, ht⟩ := card_eq_one.1 h
      rw [tells_alike hk fun θ hθ θ' hθ' => by rw [ht, mem_singleton] at hθ hθ'; rw [hθ, hθ'], mul_zero]; exact pos _ _ _
    · have h2 := tells_le (b := food go) (x := x) (a := π R x) one_le_two hk {⟨x, π R x, 1, go x (π R x)⟩, ⟨x, π R x, 0, go x (π R x)⟩} card_le_two fun θ _ => by
        by_cases h : go x (π R x) = θ <;> simp [food, Body.step, h]
      refine le_trans (mul_le_mul_of_nonneg_left h2 (by positivity)) (le_trans (le_of_eq ?_) (food_least hrate hk x _ h))
      push_cast; field_simp
  have h2 : Needed (still (food go)) (even X) (dues (still (food go)) c) x₀ (1 / (2 * Real.log (Fintype.card X))) 0 2 π :=
    needed_of_act (Idle := fun _ => False) (dues_nonneg hrate) even_nonneg even_sum (by positivity) (fun _ _ _ h => h.elim) fun R x hR _ => by
      have hk := opens_pos hR
      have k0 : (0 : ℝ) < #(opens (food go) R) := by exact_mod_cast hk
      rw [unknown_even]
      rcases (by omega : #(opens (food go) R) = 1 ∨ 2 ≤ #(opens (food go) R)) with h | h
      · rw [h]; simpa using pos R x (π R x)
      · refine le_trans (mul_le_mul_of_nonneg_left (Real.log_le_log k0 (Nat.cast_le.2 (card_le_univ _))) (by positivity)) (le_trans (le_of_eq ?_) (food_least hrate hk x _ h))
        field_simp
  have h3 := must_lose (dues_nonneg hrate) even_nonneg even_sum (by positivity) (by positivity) hK hN h1 h2
  have h4 := (abs_le.1 (short_dues (x₀ := x₀) (π := π) (still_closed h0) hD even_nonneg even_sum N)).1
  rw [hun, sub_zero, show 1 / (2 * Real.log 2) / (1 / (2 * Real.log (Fintype.card X)) * K) = Real.log (Fintype.card X) / (Real.log 2 * K) by field_simp] at h3
  rw [← short_still]
  refine le_trans (le_of_eq (by ring)) (h3.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity)))
end Moves

/-! ### What a change of claim costs from where one stands -/

section Change
open NoChance (Body True' loss Holds)
variable {ι : Type*} (c : Claims X A ι) (pick : List (Step X A) → ι)

open Classical in
/-- What was promised and fell away at each change of claim: what the old one held the state before the act to be worth, less what the new one holds the state after it to be worth, and what the act earned short of the old one's rate. -/
noncomputable def fallen : List (Step X A) → ℝ
  | [] => 0
  | s :: R => fallen R + if err c (cur c pick R).1 s = 0 then 0 else c.v (cur c pick R).1 s.x - c.v (pick (s :: R)) s.y + (c.rate (cur c pick R).1 - s.r)

variable {c pick}

/-- **What the rule earns, exactly**, in any world without chance, `pick` any reading of the record: the rates of the claims lived by, less what fell away, less a difference at the ends. No spread `D` for a change. -/
theorem rule_earns (w : Body X A) (x₀ : X) : ∀ n, w.earns (rule c pick) x₀ n =
    along (fun R _ => c.rate (cur c pick R).1) (w.life (rule c pick) x₀ n).1 - fallen c pick (w.life (rule c pick) x₀ n).1 + (c.v (pick []) x₀ - c.v (cur c pick (w.life (rule c pick) x₀ n).1).1 (w.life (rule c pick) x₀ n).2)
  | 0 => by simp [Body.earns, Body.life, along, fallen, cur]
  | n + 1 => by
    have ih := rule_earns w x₀ n
    simp only [Body.earns, Body.life, tot_cons, along] at ih ⊢
    set z := w.life (rule c pick) x₀ n
    rw [ih, fallen]
    have hr : (w.step z.2 (rule c pick z.1 z.2)).r = w.pay z.2 (rule c pick z.1 z.2) := rfl
    by_cases he : err c (cur c pick z.1).1 (w.step z.2 (rule c pick z.1 z.2)) = 0
    · rw [ite_eq_left he, show cur c pick (w.step z.2 (rule c pick z.1 z.2) :: z.1) = cur c pick z.1 by rw [cur, ite_eq_left he]]
      have h1 : c.v (cur c pick z.1).1 z.2 - (w.pay z.2 (rule c pick z.1 z.2) - c.rate (cur c pick z.1).1 + c.v (cur c pick z.1).1 (w.next z.2 (rule c pick z.1 z.2))) = 0 := he
      rw [hr]; linarith
    · rw [ite_eq_right he, show (cur c pick (w.step z.2 (rule c pick z.1 z.2) :: z.1)).1 = pick (w.step z.2 (rule c pick z.1 z.2) :: z.1) by rw [cur, ite_eq_right he]]
      simp only [Body.step]; ring
end Change
end PriceOfNats
end Bamdp

#print axioms Bamdp.PriceOfNats.at_most
#print axioms Bamdp.PriceOfNats.must_lose
#print axioms Bamdp.PriceOfNats.near_bayes
#print axioms Bamdp.PriceOfNats.short_dues
#print axioms Bamdp.PriceOfNats.letters_both
#print axioms Bamdp.PriceOfNats.doors_loose
#print axioms Bamdp.PriceOfNats.moves_lose
#print axioms Bamdp.PriceOfNats.rule_earns
