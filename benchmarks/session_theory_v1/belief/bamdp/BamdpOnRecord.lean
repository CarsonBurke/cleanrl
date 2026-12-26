import BamdpKeyPrice


/-!
# What the lived record can say about keys, and what it can't

A body without chance, one life. Keys were given, the claims solved on the record. Which keys would lead to the life that pays more?

**It can say**
* `settled`: what a learner's life pays for as long as it runs over acts that were lived, at the places they were lived. That can be read off, also for a learner that goes on writing.
* `clash`: that keys can't hold what came. Where they read two lived links alike that paid differently, an error of half the difference squared is left, whatever the weights.

**It can't say**
* `either_way`: anything about the order of two lives that differ in how often they do one thing never lived. Bodies with the same record make the one better by any amount, either way. `by_so_much` is the exact form: raise the pay of that act by `c`, and the lives part by `c` times the difference in how often. So with pays held within bounds it holds up to those bounds.
* `any_score`: the same with keys and solved claims. Two ways to give keys, the same weight, errors and `way`, each sure of another act. Any score, also one that sees the keys at acts never lived, prefers the wrong one in one of two bodies with this record, by the whole pay.

**What would make it empty.**
* `settled` says nothing where no act is ever done twice at the very same place. In a body of real numbers that is the usual case. To say "nearly the same place" is already a key.
* `either_way` needs a life that does something new. If both run over lived acts, `settled` decides.
* It allows every body with this record. If bodies are known to be of a kind, a score can be good on the average over them. That knowledge isn't in the record.
* `clash` doesn't say that keys which clash act worse: in `KeyPrice.wrong_order` those that leave more error act best.

Not new: this is the no-free-lunch argument (Wolpert), and what is called lack of support or of coverage in learning from a fixed record. In `either_way` the lives aren't led by pay while they last; learners that go on writing are in `settled` only.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace OnRecord
open Finset

section Life
variable {S A M : Type*} [DecidableEq S] [DecidableEq A]

/-- A learner in a body without chance: what it holds and where it is after `t` acts. `f` is the place an act leads to, `r` its pay, `a` the act the learner takes, `w` what it holds after it. -/
def at' (f : S → A → S) (r : S → A → ℝ) (w : M → S → A → ℝ → S → M) (a : M → S → A) (m : M) (s : S) : ℕ → M × S
  | 0 => (m, s)
  | t + 1 => let x := at' f r w a m s t
    (w x.1 x.2 (a x.1 x.2) (r x.2 (a x.1 x.2)) (f x.2 (a x.1 x.2)), f x.2 (a x.1 x.2))

/-- The place and act at time `t`. -/
def did (f : S → A → S) (r : S → A → ℝ) (w : M → S → A → ℝ → S → M) (a : M → S → A) (m : M) (s : S) (t : ℕ) : S × A :=
  let x := at' f r w a m s t
  (x.2, a x.1 x.2)

/-- What the life pays in `n` acts. -/
def pay (f : S → A → S) (r : S → A → ℝ) (w : M → S → A → ℝ → S → M) (a : M → S → A) (m : M) (s : S) (n : ℕ) : ℝ := ∑ t ∈ range n, r (did f r w a m s t).1 (did f r w a m s t).2

/-- How often it takes the act `z.2` at the place `z.1`. -/
def times (f : S → A → S) (r : S → A → ℝ) (w : M → S → A → ℝ → S → M) (a : M → S → A) (m : M) (s : S) (n : ℕ) (z : S × A) : ℕ := #{t ∈ range n | did f r w a m s t = z}

variable {f f' : S → A → S} {r r' : S → A → ℝ} {w : M → S → A → ℝ → S → M} {a : M → S → A}

/-- **What a record settles.** Two bodies agree on all lived acts `R`. As long as a learner's life runs over `R` it is the same in both and pays the same, also if it goes on writing. So this pay can be read off the record. -/
theorem settled (R : Set (S × A)) (hf : ∀ z ∈ R, f' z.1 z.2 = f z.1 z.2) (hr : ∀ z ∈ R, r' z.1 z.2 = r z.1 z.2) (m : M) (s : S) (n : ℕ) (on : ∀ t < n, did f r w a m s t ∈ R) :
    (∀ t ≤ n, at' f' r' w a m s t = at' f r w a m s t) ∧ pay f' r' w a m s n = pay f r w a m s n := by
  have h : ∀ t ≤ n, at' f' r' w a m s t = at' f r w a m s t := fun t => by
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have h1 := hf _ (on t (by omega))
      have h2 := hr _ (on t (by omega))
      simp only [did] at h1 h2
      simp only [at', ih (by omega), h1, h2]
  refine ⟨h, sum_congr rfl fun t ht => ?_⟩
  have ht := mem_range.1 ht
  have e : did f' r' w a m s t = did f r w a m s t := by simp only [did, h t ht.le]
  rw [e]; exact hr _ (on t ht)

/-- Pay `c` more for one act at one place. -/
def raise (r : S → A → ℝ) (z : S × A) (c : ℝ) : S → A → ℝ := fun s b => r s b + if (s, b) = z then c else 0

/-- One act at one place pays `c` more. A life that isn't led by pay while it lasts then gets `c` more for each time it does that. -/
theorem by_so_much (still : ∀ m s b x y s', w m s b x s' = w m s b y s') (z : S × A) (c : ℝ) (m : M) (s : S) (n : ℕ) :
    pay f (raise r z c) w a m s n = pay f r w a m s n + c * times f r w a m s n z := by
  have h : ∀ t, at' f (raise r z c) w a m s t = at' f r w a m s t := fun t => by
    induction t with
    | zero => rfl
    | succ t ih => simp only [at', ih]; rw [still]
  have e : ∀ t, did f (raise r z c) w a m s t = did f r w a m s t := fun t => by simp only [did, h]
  simp only [pay, e, raise, sum_add_distrib, times, card_filter, Nat.cast_sum, mul_sum]
  congr 1
  refine sum_congr rfl fun t _ => ?_
  split_ifs <;> simp

/-- **What it doesn't.** Two lives, each led by claims solved on the record. If they differ in how often they do one thing that was never lived, then bodies with the very same record make the one better than the other by any amount, either way. -/
theorem either_way {M' : Type*} {w' : M' → S → A → ℝ → S → M'} {a' : M' → S → A} (still : ∀ m s b x y s', w m s b x s' = w m s b y s') (still' : ∀ m s b x y s', w' m s b x s' = w' m s b y s') (R : Set (S × A)) (z : S × A) (new : z ∉ R)
    (m : M) (m' : M') (s : S) (n : ℕ) (differ : times f r w a m s n z ≠ times f r w' a' m' s n z) (x : ℝ) :
    ∃ r' : S → A → ℝ, (∀ y ∈ R, r' y.1 y.2 = r y.1 y.2) ∧ pay f r' w a m s n - pay f r' w' a' m' s n = x := by
  have d : (times f r w a m s n z : ℝ) - times f r w' a' m' s n z ≠ 0 := sub_ne_zero.2 (Nat.cast_injective.ne differ)
  refine ⟨raise r z ((x - (pay f r w a m s n - pay f r w' a' m' s n)) / (times f r w a m s n z - times f r w' a' m' s n z)), fun y hy => ?_, ?_⟩
  · have : y ≠ z := fun e => new (e ▸ hy)
    simp [raise, this]
  · rw [by_so_much still, by_so_much still']; field_simp; ring
end Life

/-- **With keys, and claims solved.** One act was lived: it paid 1 and led to a place where two acts wait, neither ever taken. Its key is 2. Two ways to give keys there: `true` has 1 and `false` 0, or the other way round. The lived link is read the same by both, with the act that is best by the weight it leaves; so weight, errors and `way` are the same. They take different acts. Take any score of record and keys whatever: one of the two bodies has this record, and there the keys that score no worse get 0 where the others get `H`. -/
theorem any_score (H : ℝ) (score : (Bool → ℝ) → ℝ) :
    let keys : Bool → Bool → ℝ := fun k b => if b = k then 1 else 0
    let link : Bool → ℕ → Unit → ℝ := fun k _ _ => 2 - keys k k
    let weight : Bool → ℝ := fun k => LifeList.center 1 1 0 (link k) (fun _ => 1) 1 ()
    let body : Bool → Bool → ℝ := fun g b => if b = g then H else 0
    (∀ k b, b ≠ k → keys k b * weight k < keys k k * weight k) ∧
      KeyPrice.way 1 1 0 (link true) (fun _ => 1) 1 = KeyPrice.way 1 1 0 (link false) (fun _ => 1) 1 ∧
      ∃ g k, score (keys k) ≤ score (keys !k) ∧ body g k = 0 ∧ body g (!k) = H := by
  intro keys link weight body
  refine ⟨fun k b hb => ?_, ?_, ?_⟩
  · have : 0 < weight k := by
      simp [weight, link, keys, LifeList.center, LifeList.cov, Belief.gain, Belief.spread, dotProduct, Matrix.mulVec]; norm_num
    simpa [keys, hb] using this
  · simp [link, keys]
  · rcases le_total (score (keys true)) (score (keys false)) with h | h
    · exact ⟨false, true, h, by simp [body], by simp [body]⟩
    · exact ⟨true, false, h, by simp [body], by simp [body]⟩

/-- **What a record can say against keys.** Two lived links that the keys read alike paid `a` and `b`: whatever the weights, the errors left are at least `(a - b)² / 2`. More weights or better solving don't help; only keys that tell the two apart. -/
theorem clash {k : Type*} [Fintype k] (d w : k → ℝ) (a b : ℝ) : (a - b) ^ 2 / 2 ≤ (a - d ⬝ᵥ w) ^ 2 + (b - d ⬝ᵥ w) ^ 2 := by nlinarith [sq_nonneg (a + b - 2 * (d ⬝ᵥ w))]
end OnRecord
end Bamdp

#print axioms Bamdp.OnRecord.settled
#print axioms Bamdp.OnRecord.by_so_much
#print axioms Bamdp.OnRecord.either_way
#print axioms Bamdp.OnRecord.any_score
#print axioms Bamdp.OnRecord.clash
