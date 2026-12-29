import Mathlib.Tactic

/-!
# Regret charged at the learner's actual block starts

Compare two supplied courses on a common conditional law of the next
history. Histories may include time, a latent-body belief, the learner's
weights and everything its next write will use. Pay and the transition
operator are conditional on the issued command. The reference may be a
Bayes course under the same prior.

A list of lengths partitions the accounting. It does not constrain either
course. At each block start the critic is determined by the past there.
Its functions stay fixed for that comparison, but their arguments change
as each course keeps learning. At the boundary both courses are credited
with the reference value of the remaining life. Only the learner's end
law supplies the starts of the next comparison.

The proof uses positive linear expectation operators. It neither assumes
coverage of reference histories nor takes expectations of a critic selected
on a new tape as though that critic were fixed in advance.
-/

namespace LifeBlocks
noncomputable section

abbrev Level (X : Type*) := X → ℝ
abbrev Row (X A : Type*) := X → A → ℝ

/-- One-step conditional expectation over the outcome and the real write. -/
structure Law (X A : Type*) where
  pay : Row X A
  after : Level X →ₗ[ℝ] Row X A
  mono : Monotone after

/-- Integrate over the commands of this course at each given history. -/
structure Course (X A : Type*) where
  issue : Row X A →ₗ[ℝ] Level X
  level : ∀ v : Level X, issue (fun x _ => v x) = v
  mono : Monotone issue

/-- The zero-reach level is anchored. The level may be the maximum
over commands. Only the upper bound uses domination of the command claims. -/
structure Chain (X A : Type*) where
  value : ℕ → Level X
  claim : ℕ → Row X A
  zero : value 0 = 0

variable {X A : Type*}

def Chain.gap (F : Chain X A) (n : ℕ) : Row X A :=
  (fun x _ => F.value n x) - F.claim n

def Chain.miss (F : Chain X A) (K : Law X A) (n : ℕ) : Row X A :=
  F.claim n - K.pay - K.after (F.value (n - 1))

variable (K : Law X A) (p b : Course X A)

/-- Conditional sum of row readings along a course, indexed by time left. -/
def tally (f : ℕ → Row X A) : ℕ → Level X
  | 0 => 0
  | n + 1 => p.issue (f (n+1)) + p.issue (K.after (tally f n))

def pay (n : ℕ) := tally K p (fun _ => K.pay) n

/-- Conditional expectation of a level at the end of the block. -/
def atEnd (v : Level X) : ℕ → Level X
  | 0 => v
  | n + 1 => p.issue (K.after (atEnd v n))

theorem end_sub (v w : Level X) (n : ℕ) :
    atEnd K p (v - w) n = atEnd K p v n - atEnd K p w n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [atEnd, ih, map_sub, map_sub, atEnd, atEnd]

theorem end_mono (n : ℕ) {v w : Level X} (h : v ≤ w) :
    atEnd K p v n ≤ atEnd K p w n := by
  induction n with
  | zero => exact h
  | succ n ih => exact p.mono (K.mono ih)

theorem pay_append (n m : ℕ) :
    pay K p (n+m) = pay K p n + atEnd K p (pay K p m) n := by
  induction n with
  | zero => rw [Nat.zero_add, atEnd, show pay K p 0 = 0 from rfl, zero_add]
  | succ n ih =>
    have tick (j : ℕ) : pay K p (j+1) = p.issue K.pay + p.issue (K.after (pay K p j)) := rfl
    rw [Nat.succ_add, tick, tick n, ih, map_add, map_add, atEnd, add_assoc]

theorem telescope (F : Chain X A) (n : ℕ) :
    tally K p F.gap n + tally K p (F.miss K) n = F.value n - pay K p n := by
  induction n with
  | zero => rw [F.zero, tally, tally, show pay K p 0 = 0 from rfl, sub_zero, add_zero]
  | succ n ih =>
    have tick : pay K p (n+1) = p.issue K.pay + p.issue (K.after (pay K p n)) := rfl
    have step := congrArg (fun v => p.issue (K.after v)) ih
    simp only [map_add, map_sub] at step
    rw [tally, tally, tick, Chain.gap, Chain.miss, Nat.add_sub_cancel]
    simp only [map_sub, p.level]
    linear_combination (norm := abel) step

/-- At a single shared start, compare both courses for n turns and
then grant both the same continuation function. -/
def block (F : Chain X A) (n : ℕ) (u : Level X) : Level X :=
  tally K p F.gap n - tally K b F.gap n +
    (tally K p (F.miss K) n - tally K b (F.miss K) n) +
    (atEnd K b u n - atEnd K p u n)

theorem block_eq (F : Chain X A) (n : ℕ) (u : Level X) :
    block K p b F n u =
      (pay K b n + atEnd K b u n) - (pay K p n + atEnd K p u n) := by
  unfold block
  linear_combination (norm := abel) telescope K p F n - telescope K b F n

/-- A charge is specified by block size, turns after the block and
the actual history at its start. Only p supplies the next start. -/
def starts (charge : ℕ → ℕ → Level X) : List ℕ → Level X
  | [] => 0
  | n :: ns => charge n ns.sum + atEnd K p (starts charge ns) n

def charge (fit : ℕ → ℕ → X → Chain X A) (n m : ℕ) : Level X :=
  fun x => block K p b (fit n m x) n (pay K b m) x

theorem at_start (fit : ℕ → ℕ → X → Chain X A) (n m : ℕ) :
    charge K p b fit n m =
      pay K b (n+m) - (pay K p n + atEnd K p (pay K b m) n) := by
  funext x
  unfold charge
  rw [block_eq, pay_append K b]

/-- The total loss is exactly the sum of conditional block charges
at starts under p, for any partition and critic selection by history. -/
theorem life (fit : ℕ → ℕ → X → Chain X A) (ns : List ℕ) :
    pay K b ns.sum - pay K p ns.sum = starts K p (charge K p b fit) ns := by
  induction ns with
  | nil => exact sub_self (0 : Level X)
  | cons n ns ih =>
    rw [List.sum_cons, starts, ← ih, at_start, end_sub, pay_append K p]
    abel

theorem starts_mono {c d : ℕ → ℕ → Level X}
    (h : ∀ n m, c n m ≤ d n m) (ns : List ℕ) :
    starts K p c ns ≤ starts K p d ns := by
  induction ns with
  | nil => exact le_rfl
  | cons n ns ih => exact add_le_add (h n ns.sum) (end_mono K p n ih)

theorem tally_nonneg {f : ℕ → Row X A} (hf : ∀ k, 0 ≤ f k) (n : ℕ) :
    0 ≤ tally K p f n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
    have pos := p.mono (hf (n+1))
    have next := p.mono (K.mono ih)
    rw [map_zero] at pos
    rw [map_zero, map_zero] at next
    exact add_nonneg pos next

/-- The reference action gap is favourable and can be dropped. Only
the signed difference of residuals is charged. There is no requirement
that either course be greedy or keep using the frozen chain. -/
theorem life_le (fit : ℕ → ℕ → X → Chain X A)
    (dom : ∀ n m x k, 0 ≤ (fit n m x).gap k) (ns : List ℕ) :
    pay K b ns.sum - pay K p ns.sum ≤
      starts K p (fun n m x =>
        let F := fit n m x
        let u := pay K b m
        tally K p F.gap n x +
          (tally K p (F.miss K) n x - tally K b (F.miss K) n x) +
          (atEnd K b u n x - atEnd K p u n x)) ns := by
  rw [life K p b fit]
  apply starts_mono
  intro n m x
  exact add_le_add (add_le_add (sub_le_self _ (tally_nonneg K b (dom n m x) n x))
    le_rfl) le_rfl

end
end LifeBlocks

#print axioms LifeBlocks.telescope
#print axioms LifeBlocks.block_eq
#print axioms LifeBlocks.life
#print axioms LifeBlocks.life_le
