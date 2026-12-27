import BamdpWorthOfSwitching

/-!
# Trying another course, with the right to stop

`BamdpWorthOfSwitching` prices a look by the switch it allows, and with the readout alone as belief its courses were taken not to learn. Then a try that takes many looks to tell is worth nought. Mended here: a course may itself learn, as "go on until it has lost `a` in all, then go back". The reduction and that course are the reader's.

* `one_number`: of many weights, with looks at one key `f`, what bears on one switch `Δ = F j - F j₀` is a single unknown: spread `τ = (Δ · P f)² / (f · P f)`, noise `v τ / (f · P f)`. A look moves `Δ · m` as widely as a look at that unknown would, and leaves the unknown's own spread; the noise stays as it is.
* `promise`: let there be any courses, learning or not, each with what it brings by the agent's own forecast, `C`. At every turn take the first act of the best one now and then choose afresh. Then what the agent brings is no less than what the best of them promised at the start, less what each choice fell short of the best by. No critic is fitted. The courses must be such that what is left of one is again one of them.
* `stop`, `stop_left`: "stop when `a` is lost" is such a family: after a turn that pays `y`, what is left of it is "stop when `a + y` is lost". So `a` isn't set by hand: it is chosen afresh each turn by what it promises, and not trying at all is among them.
* `stop_promise`: the two together.

**Reading.** By the reader, against the best agent for the prior worked out on a grid, two courses, one unknown (`P = 1`): 23.8 for 23.8 where one look ahead, or any number of looks set ahead, says nought; 17.3 for 17.5 and 10.4 for 10.3 in others. His formula lets the agent stop within a turn, so it can be a little high, by a lot where little is at stake (.31 for .17). `promise` is about whole turns.

## Limits

* The SHAPE of these courses, a set loss, is put in by hand. It is one family among all that can be told in surprises (`BamdpInSurprises`), and `promise` holds for any family that keeps what is left of each.
* The promises must be known. No closed form is known here for "stop when `a` is lost" in whole turns. Promises off by at most `ε` make `η` up to `2 ε` at every choice, so errors add up over the turns; to choose afresh less often pays them less often.
* It promises what the best course on offer does, not what the best agent does. That the two are close is seen in two courses with one unknown and not proved.
* "By the agent's own forecast": where the prior or the keys are wrong, so is the promise.
* `one_number` is for looks at one key over and over. Looks at several keys that help each other, looks that move the body, and moves that aren't known are not in it.
* That there is another course, `F j`, is given. A course never lived must be put together from what the memory holds of its parts.
-/

namespace BamdpStopOnBadNews

open Finset Matrix

section one_number
open BamdpWorthOfLearning
variable {k : Type*} [Fintype k]

/-- What a look at `f` leaves of `P f`. -/
lemma left_key {v : ℝ} {P : Matrix k k ℝ} {f : k → ℝ} (hs : width v P f ≠ 0) :
    left v P f *ᵥ f = (v / width v P f) • (P *ᵥ f) := by
  rw [left, sub_mulVec, smul_mulVec, vecMulVec_mulVec]
  ext i
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop,
    MulOpposite.unop_op]
  have e : P *ᵥ f ⬝ᵥ f = width v P f - v := by rw [width, dotProduct_comm]; ring
  rw [e]
  field_simp
  ring

/-- **One switch, one key, one unknown.** With `q = f · P f`, `d = Δ · P f`, spread `τ = d² / q` and noise
`n = v τ / q`: the square of how far a look moves `Δ · m`; what it leaves of the spread; the noise. -/
theorem one_number {v : ℝ} {P : Matrix k k ℝ} {f : k → ℝ} (Δ : k → ℝ) (hv : 0 < v)
    (hq : 0 < f ⬝ᵥ P *ᵥ f) (hd : Δ ⬝ᵥ P *ᵥ f ≠ 0) :
    let q := f ⬝ᵥ P *ᵥ f
    let τ := (Δ ⬝ᵥ P *ᵥ f) ^ 2 / q
    let n := v * τ / q
    let q' := f ⬝ᵥ left v P f *ᵥ f
    let τ' := (Δ ⬝ᵥ left v P f *ᵥ f) ^ 2 / q'
    width v P f * (Δ ⬝ᵥ P *ᵥ f / width v P f) ^ 2 = τ ^ 2 / (n + τ) ∧
      τ' = τ * n / (n + τ) ∧ v * τ' / q' = n := by
  have hs : 0 < width v P f := by rw [width]; linarith
  intro q τ n q' τ'
  have eq : q' = v / width v P f * q := by
    simp only [q', q, left_key hs.ne', dotProduct_smul, smul_eq_mul]
  have ed : Δ ⬝ᵥ left v P f *ᵥ f = v / width v P f * (Δ ⬝ᵥ P *ᵥ f) := by
    rw [left_key hs.ne', dotProduct_smul, smul_eq_mul]
  have hq0 : 0 < q := hq
  have w : width v P f = v + q := rfl
  rw [w] at eq ed hs ⊢
  simp only [τ', n, τ, ed, eq]
  refine ⟨?_, ?_, ?_⟩ <;> field_simp

end one_number

variable {X A O J : Type*} [Fintype O]

/-- A body as the agent foresees it: pay, chances and where it goes; `X` holds what is seen and the weights. -/
structure Foreseen (X A O : Type*) [Fintype O] where
  pay : X → A → ℝ
  p : X → A → O → ℝ
  next : X → A → O → X
  pos : ∀ x a o, 0 ≤ p x a o
  one : ∀ x a, ∑ o, p x a o = 1

/-- What a rule brings over `n` turns. -/
def brings (B : Foreseen X A O) (r : ℕ → X → A) : ℕ → X → ℝ
  | 0, _ => 0
  | n + 1, x => B.pay x (r n x) + ∑ o, B.p x (r n x) o * brings B r n (B.next x (r n x) o)

/-- What a course brings: its act now, and what is left of it after what is seen. -/
def course (B : Foreseen X A O) (act : J → X → A) (rest : J → X → O → J) : ℕ → J → X → ℝ
  | 0, _, _ => 0
  | n + 1, j, x => B.pay x (act j x)
      + ∑ o, B.p x (act j x) o * course B act rest n (rest j x o) (B.next x (act j x) o)

/-- **To choose afresh each turn brings no less than was promised.** `pick` falls short of the best course
by at most `η`. -/
theorem promise (B : Foreseen X A O) (act : J → X → A) (rest : J → X → O → J)
    (pick : ℕ → X → J) (η : ℕ → ℝ)
    (h : ∀ n x j, course B act rest (n + 1) j x ≤ course B act rest (n + 1) (pick n x) x + η n)
    (n : ℕ) : ∀ x j, course B act rest n j x - ∑ i ∈ range n, η i
      ≤ brings B (fun n x => act (pick n x) x) n x := by
  induction n with
  | zero => intro x j; simp [course, brings]
  | succ n ih =>
    intro x j
    have h1 := h n x j
    set a := act (pick n x) x with ha
    have h2 : ∑ o, B.p x a o * (course B act rest n (rest (pick n x) x o) (B.next x a o)
          - ∑ i ∈ range n, η i)
        ≤ ∑ o, B.p x a o * brings B (fun n x => act (pick n x) x) n (B.next x a o) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _ _) (B.pos x a o)
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, B.one, one_mul] at h2
    have h3 : course B act rest (n + 1) (pick n x) x = B.pay x a
        + ∑ o, B.p x a o * course B act rest n (rest (pick n x) x o) (B.next x a o) := rfl
    have h4 : brings B (fun n x => act (pick n x) x) (n + 1) x = B.pay x a
        + ∑ o, B.p x a o * brings B (fun n x => act (pick n x) x) n (B.next x a o) := rfl
    rw [sum_range_succ, h4]
    linarith

/-- Try (`true`) while there is something left to lose, else go back (`false`). -/
noncomputable def stop (a : ℝ) (_ : X) : Bool := decide (0 < a)

/-- What is left of it after a turn that paid `y`. Once stopped, stopped. -/
noncomputable def stop_left (y : X → O → ℝ) (a : ℝ) (x : X) (o : O) : ℝ :=
  if 0 < a then a + y x o else a

omit [Fintype O] in
/-- What has been lost in all is what counts: `t` turns on, not stopped before, what is left to lose is `a`
and all that was paid. -/
theorem stop_sum (y : X → O → ℝ) (a : ℝ) (x : ℕ → X) (o : ℕ → O) (n : ℕ)
    (on : ∀ t < n, 0 < a + ∑ i ∈ range t, y (x i) (o i)) :
    Nat.rec (motive := fun _ => ℝ) a (fun t b => stop_left y b (x t) (o t)) n
      = a + ∑ i ∈ range n, y (x i) (o i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have e := ih fun t ht => on t (ht.trans (Nat.lt_succ_self n))
    change stop_left y (Nat.rec (motive := fun _ => ℝ) a
      (fun t b => stop_left y b (x t) (o t)) n) (x n) (o n) = _
    rw [e, stop_left, ite_eq_left (on n (Nat.lt_succ_self n)), sum_range_succ, add_assoc]

/-- **So the agent that sets afresh each turn how much it is ready to lose** brings no less than any such
loss set at the start would have, never trying among them. -/
theorem stop_promise (B : Foreseen X Bool O) (y : X → O → ℝ) (pick : ℕ → X → ℝ) (η : ℕ → ℝ)
    (h : ∀ n x a, course B stop (stop_left y) (n + 1) a x
      ≤ course B stop (stop_left y) (n + 1) (pick n x) x + η n) (n : ℕ) (x : X) (a : ℝ) :
    course B stop (stop_left y) n a x - ∑ i ∈ range n, η i
      ≤ brings B (fun n x => stop (pick n x) x) n x :=
  promise B stop (stop_left y) pick η h n x a

end BamdpStopOnBadNews

#print axioms BamdpStopOnBadNews.one_number
#print axioms BamdpStopOnBadNews.promise
#print axioms BamdpStopOnBadNews.stop_sum
#print axioms BamdpStopOnBadNews.stop_promise
