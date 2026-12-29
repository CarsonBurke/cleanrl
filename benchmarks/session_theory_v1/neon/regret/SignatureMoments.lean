import Mathlib.Tactic

/-!
# The mean and covariance of every old-rule value can miss a new rule

There are three observations before an absorbing terminal state. The
first two signs a and b are fair and independent. In one law c = a b,
in the other c = −a b. A command of zero is repeated under the held rule.

At every possible landing in a given stage its one-turn held value names
the coordinate exactly. Knowing the entire old action value *in one
body* thus distinguishes its possible landings. Each fixed query of that
function sees at most one sign. Every pair of queries has the same joint
law in the two beliefs, including off-path queries and different ages.

All lived pay and landing coordinates and their local derivatives coincide.
The return of a supplied changed rule depends on the product of all three
signs. The two discrete laws are not jointly Gaussian.
-/

namespace SignatureMoments
noncomputable section

structure World where
  a : ℝ
  b : ℝ
  c : ℝ

inductive Place where
  | start
  | middle (s : ℝ)
  | last (z : ℝ)
  | done

open Place

def pay (w : World) : Place → ℝ → ℝ
  | start, _ => 0
  | middle s, _ => s
  | last z, u => z * (1 + w.c * u)
  | done, _ => 0

def move (w : World) : Place → ℝ → Place
  | start, x => middle (w.a * x^2)
  | middle s, y => last (w.b * s * y)
  | last _, _ => done
  | done, _ => done

/-- The first act is x, and the supplied continuation always issues t. -/
def Q (w : World) (t : ℝ) : ℕ → Place → ℝ → ℝ
  | 0, _, _ => 0
  | n+1, s, x => pay w s x + Q w t n (move w s x) t

def coord : Place → ℝ
  | middle s => s
  | last z => z
  | _ => 0

theorem separates (w : World) (n : ℕ) (s : Place) :
    Q w 0 (n+1) s 0 = coord s := by
  induction n generalizing s with
  | zero => cases s <;> simp [Q, pay, coord]
  | succ n ih =>
    rw [Q, ih]
    cases s <;> simp [move, pay, coord]

/-- Even local first derivatives agree at the three actual observations.
We give the incoming state and command arbitrary joint directions. -/
theorem local_rows (w : World) (x y z : ℝ) :
    (∀ s : Place, pay w s 0 = coord s) ∧
    move w start 0 = middle 0 ∧ move w (middle 0) 0 = last 0 ∧
    move w (last 0) 0 = done ∧
    HasDerivAt (fun t : ℝ => coord (move w start (t*x))) 0 0 ∧
    HasDerivAt (fun t : ℝ => coord (move w (middle (t*z)) (t*y))) 0 0 ∧
    HasDerivAt (fun t : ℝ => pay w (last (t*z)) (t*y)) z 0 := by
  have d (v : ℝ) : HasDerivAt (fun t : ℝ => t * v) v 0 := by
    simpa using (hasDerivAt_id' (0:ℝ)).mul_const v
  refine ⟨fun s => ?_, ?_, ?_, rfl, ?_, ?_, ?_⟩
  · cases s <;> simp [pay, coord]
  · simp [move]
  · simp [move]
  · simpa [move, coord] using ((d x).pow 2).const_mul w.a
  · simpa [move, coord, Pi.mul_def] using ((d z).const_mul w.b).mul (d y)
  · simpa [pay, Pi.mul_def] using (d z).mul (((d y).const_mul w.c).const_add 1)

def average (b : ℝ) (f : World → ℝ) :=
  (f ⟨1,1,b⟩ + f ⟨1,-1,-b⟩ + f ⟨-1,1,-b⟩ + f ⟨-1,-1,b⟩) / 4

def signAt (w : World) : Place → ℝ
  | start => w.a
  | middle _ => w.b
  | last _ => w.c
  | done => 0

theorem two_signs (s t : Place) (f : ℝ → ℝ → ℝ) :
    average 1 (fun w => f (signAt w s) (signAt w t)) =
    average (-1) (fun w => f (signAt w s) (signAt w t)) := by
  cases s <;> cases t <;> norm_num [average, signAt] <;> ring

/-- Making all three signs equal to the relevant one leaves this old-rule
query unchanged. -/
theorem one_sign (w : World) (s : Place) (x : ℝ) (n : ℕ) :
    Q w 0 n s x =
      Q ⟨signAt w s, signAt w s, signAt w s⟩ 0 n s x := by
  match n with
  | 0 => rfl
  | 1 => cases s <;> rfl
  | n + 2 =>
    rw [Q, separates, Q, separates]
    cases s <;> rfl

/-- The test f is arbitrary. In particular take it to be either
coordinate, their product or an indicator for any pair of values. -/
theorem pair_law (s t : Place) (x y : ℝ) (n m : ℕ) (f : ℝ → ℝ → ℝ) :
    average 1 (fun w => f (Q w 0 n s x) (Q w 0 m t y)) =
    average (-1) (fun w => f (Q w 0 n s x) (Q w 0 m t y)) := by
  have h : (fun w => f (Q w 0 n s x) (Q w 0 m t y)) =
      (fun w => f (Q ⟨signAt w s, signAt w s, signAt w s⟩ 0 n s x)
        (Q ⟨signAt w t, signAt w t, signAt w t⟩ 0 m t y)) := by
    funext w
    exact congrArg₂ f (one_sign w s x n) (one_sign w t y m)
  rw [h]
  exact two_signs s t (fun a b => f (Q ⟨a,a,a⟩ 0 n s x) (Q ⟨b,b,b⟩ 0 m t y))

theorem changed_rule (b t : ℝ) :
    average b (fun w => Q w t 3 start t) = b * t^4 := by
  simp [average, Q, pay, move]
  ring

theorem separation (t : ℝ) :
    average 1 (fun w => Q w t 3 start t) -
    average (-1) (fun w => Q w t 3 start t) = 2 * t^4 := by
  rw [changed_rule, changed_rule]
  ring

end
end SignatureMoments

#print axioms SignatureMoments.separates
#print axioms SignatureMoments.local_rows
#print axioms SignatureMoments.two_signs
#print axioms SignatureMoments.one_sign
#print axioms SignatureMoments.pair_law
#print axioms SignatureMoments.changed_rule
#print axioms SignatureMoments.separation
