import PaymentRevisions

/-!
# The price of ignorance on the same course

Two observers see the same commands, payments, landings and updates.
One can see more, for example the fixed hidden body. Neither changes
the issuing program. On selected instants, the public forecast increment
has conditional mean zero even given the richer history. This holds
when the next observation is a fresh command draw.

The extra observer's forecast of a real payment can have a different
command contrast. The total squared difference is paid for exactly by
the difference in squared revisions at the other instants, after initial
and terminal level uncertainty. All expectations are under the same
joint law. The monotonicity is in expectation.
-/

namespace ToldBody
noncomputable section
open Finset MemoryBill PaymentRevisions

variable {Ω X Z : Type*} [Fintype Ω] {n : ℕ} {p Y : Ω → ℝ}
    {x : ℕ → Ω → X} {z : ℕ → Ω → Z}

def value (p Y : Ω → ℝ) (x : ℕ → Ω → X) (t : ℕ) := mean p Y (x t)

def change (p Y : Ω → ℝ) (x : ℕ → Ω → X) (t : ℕ) :=
  cost p (value p Y x (t+1)) (value p Y x t)

def gap (p Y : Ω → ℝ) (x : ℕ → Ω → X) (z : ℕ → Ω → Z) (t : ℕ) :=
  cost p (value p Y z t) (value p Y x t)

def refines (x : ℕ → Ω → X) (z : ℕ → Ω → Z) (n : ℕ) : Prop :=
  ∀ t ≤ n, ∀ i l, z t i = z t l → x t i = x t l

private theorem step (hp : ∀ i, 0 ≤ p i) (hx : records x n)
    {t : ℕ} (ht : t < n) (Y : Ω → ℝ) :
    change p Y x t = cost p Y (value p Y x t) - cost p Y (value p Y x (t+1)) := by
  have v : visible (x (t+1)) (value p Y x t) := fun i l h =>
    visible_mean _ _ _ i l (hx (t+1) ht t (Nat.le_succ t) i l h)
  exact eq_sub_of_add_eq' (projection hp Y v).symm

/-- Every instant reallocates uncertainty between the two observers. -/
theorem difference (hp : ∀ i, 0 ≤ p i) (hx : records x n) (hz : records z n)
    (hr : refines x z n) {t : ℕ} (ht : t < n) (Y : Ω → ℝ) :
    gap p Y x z (t+1) - gap p Y x z t = change p Y z t - change p Y x t := by
  have a (s : ℕ) (hs : s ≤ n) :
      cost p Y (value p Y x s) = cost p Y (value p Y z s) + gap p Y x z s := by
    exact projection (x := z s) hp Y
      (fun i l h => visible_mean _ _ _ i l (hr s hs i l h))
  rw [step hp hz ht, step hp hx ht, a t ht.le, a (t+1) ht]
  ring

/-- Exposing a fresh draw can *increase* the squared gap. The increase
is exactly the error of the public contrast relative to the told one. -/
theorem command (hp : ∀ i, 0 ≤ p i) (hz : records z n)
    (hr : refines x z n) {t : ℕ} (ht : t < n)
    (hc : drift p z (value p Y x) t = 0) :
    gap p Y x z (t+1) - gap p Y x z t =
      cost p (err p z Y (value p Y x) (t+1)) (err p z Y (value p Y x) t) := by
  let e := err p z Y (value p Y x)
  have hv : visible (z t) (fun i => 2 * e t i) := by
    intro i l h
    simp only [e, err, value, visible_mean _ _ (z t) i l h,
      visible_mean _ _ (x t) i l (hr t ht.le i l h)]
  have h := innovation (Y := Y) (F := value p Y x) hp hz ht hv
  rw [← add_zero (cost p _ _), ← h]
  unfold gap cost
  rw [← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [adjusted, sum_range_succ, hc, Pi.zero_apply, add_zero]
  simp only [e, err, value]
  ring

/-- The full bill including the terminal level gap on an unfinished
record. On a finished tape both observers know the actual payment, so
that gap vanishes. The told observer's other revisions vanish only if
all remaining randomness is revealed on the selected instants. -/
theorem total (hp : ∀ i, 0 ≤ p i) (hx : records x n) (hz : records z n)
    (hr : refines x z n) {acts : Finset ℕ} (ha : acts ⊆ range n)
    (hc : ∀ t ∈ acts, drift p z (value p Y x) t = 0) :
    errors p z Y (value p Y x) acts + gap p Y x z 0 +
      (∑ t ∈ range n \ acts, change p Y z t) =
    gap p Y x z n + ∑ t ∈ range n \ acts, change p Y x t := by
  let d := fun t => gap p Y x z (t+1) - gap p Y x z t
  have parts : (∑ t ∈ range n \ acts, d t) + ∑ t ∈ acts, d t = ∑ t ∈ range n, d t :=
    sum_sdiff ha
  have one : (∑ t ∈ acts, d t) = errors p z Y (value p Y x) acts :=
    sum_congr rfl fun t ht => command hp hz hr (mem_range.mp (ha ht)) (hc t ht)
  have two : (∑ t ∈ range n \ acts, d t) =
      (∑ t ∈ range n \ acts, change p Y z t) -
      (∑ t ∈ range n \ acts, change p Y x t) := by
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun t ht =>
      difference hp hx hz hr (mem_range.mp (mem_sdiff.mp ht).1) Y
  have last : ∑ t ∈ range n, d t = gap p Y x z n - gap p Y x z 0 :=
    sum_range_sub (gap p Y x z) n
  rw [one, two, last] at parts
  linarith only [parts]

end
end ToldBody

#print axioms ToldBody.difference
#print axioms ToldBody.command
#print axioms ToldBody.total
