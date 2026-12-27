import BamdpWorthOfLearning

/-!
# What knowing is worth is the sum of what heeding it gains, over the life as it goes without it

Tell the agent something of the body for nothing: a hint. What is it worth? What is told and what is seen may come in either order, so if this act is held, a hint now is
worth what the same hint is worth after the landing. From that alone, for any belief, any body, chance, hard contacts, and any way of acting that doesn't read the belief's scale:

* `now_or_after`: that sentence.
* `bellman`: the worth of a hint is what this act gains by heeding it, and the worth of the same hint at the next turn. **What is asked never changes**: what is learnt on
  the way is in the belief, and needs no carrying.
* `sum_of_heeds`: so it is the sum, over a life lived WITHOUT the hint, of how much better each act would have been with it, all later acts heeding it.
* `empty_hint`: a hint that tells nothing is worth nothing.
* `never_harms`: to an agent that acts best by its belief a hint is worth at least nought. To another it may do harm.

For a KDA memory and a hint of small strength `ε` about key `q` this is Astra's critic, who found it first in that form: the worth is `ε/2 · qᵀ S q`, and
`qᵀ S q = Σ_i |B_i P q|² + E[qᵀ S' q]`, with `B_i` how the act moves with row `i` of the readout and the square weighed by how the act's return bends. That holds for best
acts that move smoothly; checked by sums in a small case, not proved here. `BamdpLearntAnyway` needed keys that don't hang on what is learnt. Here they may.

It is the known sum of gains between two ways of acting, for one who was told against one who wasn't; what the order of news adds is that the question stays fixed.

Limits. The equations hold for any actor, but one that reads the belief's scale sees news in how likely the past was, and may even lose by a hint that tells nothing (reviewer).
`heed` is by the returns of the agent that WAS told, not of the life lived. The agent's way of acting is held: to one that never heeds, knowing is worth nothing, and rightly so. `heed` asks for the return of acts not taken, so for a critic of the
act. It prices a hint, not a try. A try is a hint and a move, and what lies between them, that where one lands may hang on what it tells, is not here
(`BamdpWorthOfLearning.joint`). The belief must be exact: with misfit the order matters. Places, bodies and hints are finite in number here.
-/

namespace BamdpHint

open Finset

variable {Ω X A H : Type*} [Fintype Ω] [Fintype X] [Fintype H]

/-- `land x a ω y`: the chance that body `ω`, at `x`, acting `a`, lands at `y`. `pay` may hang on the turns left. -/
structure Life (Ω X A : Type*) where
  land : X → A → Ω → X → ℝ
  pay : ℕ → X → A → X → ℝ

variable (L : Life Ω X A) (act : ℕ → X → (Ω → ℝ) → A)

/-- What the belief `b` holds once `y` is seen: each body's weight times its chance of it. -/
def sees (x : X) (a : A) (b : Ω → ℝ) (y : X) : Ω → ℝ := fun ω => b ω * L.land x a ω y

/-- What a life of `n` turns brings, each body by its weight, if the agent acts by `act`, which reads the belief. -/
def worth : ℕ → X → (Ω → ℝ) → ℝ
  | 0, _, _ => 0
  | n + 1, x, b => ∑ y, ((∑ ω, sees L x (act n x b) b y ω) * L.pay n x (act n x b) y
      + worth n y (sees L x (act n x b) b y))

/-- What it brings if this one act is `a`. -/
def acting (n : ℕ) (x : X) (b : Ω → ℝ) (a : A) : ℝ :=
  ∑ y, ((∑ ω, sees L x a b y ω) * L.pay n x a y + worth L act n y (sees L x a b y))

theorem worth_acting (n : ℕ) (x : X) (b : Ω → ℝ) : worth L act (n + 1) x b = acting L act n x b (act n x b) := rfl

/-- A hint: `tell ω h` is the chance that body `ω` gives `h`. -/
def told (tell : Ω → H → ℝ) (b : Ω → ℝ) (h : H) : Ω → ℝ := fun ω => b ω * tell ω h

/-- What a free hint is worth. -/
def hint (tell : Ω → H → ℝ) (n : ℕ) (x : X) (b : Ω → ℝ) : ℝ :=
  ∑ h, worth L act n x (told tell b h) - worth L act n x b

/-- What this act alone gains by heeding the hint: against the act that would have been, all later acts heeding it either way. -/
def heed (tell : Ω → H → ℝ) (n : ℕ) (x : X) (b : Ω → ℝ) : ℝ :=
  ∑ h, (worth L act (n + 1) x (told tell b h) - acting L act n x (told tell b h) (act n x b))

variable {tell : Ω → H → ℝ}

omit [Fintype Ω] [Fintype X] [Fintype H] in
/-- What is seen and what is told may come in either order. -/
theorem either_order (x : X) (a : A) (b : Ω → ℝ) (y : X) (h : H) :
    sees L x a (told tell b h) y = told tell (sees L x a b y) h := by
  funext ω; simp only [sees, told]; ring

/-- **With the act held, a hint now is worth what the same hint is worth after the landing.** -/
theorem now_or_after (sure : ∀ ω, ∑ h, tell ω h = 1) (n : ℕ) (x : X) (b : Ω → ℝ) (a : A) :
    ∑ h, acting L act n x (told tell b h) a - acting L act n x b a
      = ∑ y, hint L act tell n y (sees L x a b y) := by
  simp only [acting, hint, either_order]
  rw [sum_comm, ← sum_sub_distrib]
  refine sum_congr rfl fun y _ => ?_
  have e : ∑ h, ∑ ω, told tell (sees L x a b y) h ω = ∑ ω, sees L x a b y ω := by
    rw [sum_comm]
    refine sum_congr rfl fun ω _ => ?_
    simp only [told]
    rw [← mul_sum, sure, mul_one]
  rw [sum_add_distrib, ← sum_mul, e]
  ring

/-- **The worth of a hint has its own Bellman equation, and what is asked never changes.** -/
theorem bellman (sure : ∀ ω, ∑ h, tell ω h = 1) (n : ℕ) (x : X) (b : Ω → ℝ) :
    hint L act tell (n + 1) x b
      = heed L act tell n x b + ∑ y, hint L act tell n y (sees L x (act n x b) b y) := by
  rw [← now_or_after L act sure, heed, hint, sum_sub_distrib, worth_acting L act n x b]
  ring

/-- The sum of `e` over a life as lived without the hint. -/
def along (e : ℕ → X → (Ω → ℝ) → ℝ) : ℕ → X → (Ω → ℝ) → ℝ
  | 0, _, _ => 0
  | n + 1, x, b => e n x b + ∑ y, along e n y (sees L x (act n x b) b y)

/-- **What knowing is worth is the sum of what heeding it gains at each later act**, over the life as it goes without it. -/
theorem sum_of_heeds (sure : ∀ ω, ∑ h, tell ω h = 1) (n : ℕ) (x : X) (b : Ω → ℝ) :
    hint L act tell n x b = along L act (heed L act tell) n x b := by
  induction n generalizing x b with
  | zero => simp [hint, worth, along]
  | succ n ih => rw [bellman L act sure, along]; simp only [ih]

/-- If the agent acts best by what it believes, no hint is worth less than nought. -/
theorem never_harms (sure : ∀ ω, ∑ h, tell ω h = 1)
    (best : ∀ n x b a, acting L act n x b a ≤ worth L act (n + 1) x b) (n : ℕ) (x : X) (b : Ω → ℝ) :
    0 ≤ hint L act tell n x b := by
  rw [sum_of_heeds L act sure]
  induction n generalizing x b with
  | zero => exact le_rfl
  | succ n ih => exact add_nonneg (sum_nonneg fun h _ => sub_nonneg.2 (best _ _ _ _)) (sum_nonneg fun y _ => ih _ _)

/-- An actor that reads the belief and not its scale: how likely the past was is no news. -/
def Scaleless : Prop := ∀ n x (b : Ω → ℝ) (c : ℝ), 0 < c → act n x (c • b) = act n x b

theorem worth_nought (n : ℕ) (x : X) : worth L act n x (0 : Ω → ℝ) = 0 := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    have e : ∀ a y, sees L x a (0 : Ω → ℝ) y = 0 := fun a y => by funext ω; simp [sees]
    simp [worth, e, ih]

theorem worth_scale (free : Scaleless act) (n : ℕ) (x : X) (b : Ω → ℝ) {c : ℝ} (hc : 0 ≤ c) :
    worth L act n x (c • b) = c * worth L act n x b := by
  rcases hc.eq_or_lt with rfl | hc
  · rw [zero_smul, worth_nought, zero_mul]
  induction n generalizing x b with
  | zero => simp [worth]
  | succ n ih =>
    have e : ∀ a y, sees L x a (c • b) y = c • sees L x a b y := fun a y => by
      funext ω; simp only [sees, Pi.smul_apply, smul_eq_mul]; ring
    simp only [worth, free n x b c hc, e, ih, Pi.smul_apply, smul_eq_mul, ← mul_sum]
    rw [mul_sum]
    refine sum_congr rfl fun y _ => ?_
    ring

/-- To such an actor **a hint that tells nothing is worth nothing**. -/
theorem empty_hint (free : Scaleless act) {q : H → ℝ} (h0 : ∀ h, 0 ≤ q h) (h1 : ∑ h, q h = 1) (n : ℕ) (x : X) (b : Ω → ℝ) :
    hint L act (fun _ h => q h) n x b = 0 := by
  have e : ∀ h, told (fun _ h => q h) b h = q h • b := fun h => by
    funext ω; simp only [told, Pi.smul_apply, smul_eq_mul]; ring
  simp only [hint, e, worth_scale L act free n x b (h0 _)]
  rw [← sum_mul, h1, one_mul, sub_self]

#print axioms empty_hint
#print axioms now_or_after
#print axioms bellman
#print axioms sum_of_heeds
#print axioms never_harms

end BamdpHint
