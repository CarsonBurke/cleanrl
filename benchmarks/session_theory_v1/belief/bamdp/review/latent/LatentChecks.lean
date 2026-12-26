import BamdpLatent
import BamdpMoments
import BamdpWriteRule

/-!
# Checks of `BamdpLatent`, `BamdpMoments`, `BamdpWriteRule`

* `is_bellman`: the condition of `both_halves` is Bellman's equation with the act that reaches the largest value, word for word.
* `both_halves_can`: it is enough, and needed, at the memories that can come up. `both_halves` asks it of impossible ones too.
* `loss_is`: with claims that are right about the own policy the loss **is** the gain that could be foreseen on the best policy's way. `ways_enough`: two sums, one on each way, are all that is needed.
* `acts_alike`: a latent under which one acts Bayes-optimally and no `Q` agrees. `enough_iff` is about worth, not about acting.
* `high_claim`: trying at the first moment of each kind is a learner in the sense of `never_tried`, without chance. `from_others`: so is one that tries a kind because another kind paid.
* `tied`: with kinds tied by the prior a learner beats all choices fixed before the life though no kind returns.
* `plain_sized`: with a size for the write, writing along the key is right with noise too, if doubt at the key leans on no other key.
* `size_by_error`: if the size may depend on the error, `only_rule` fails: another write is as little foreseen in the linear sense, and one that is right in the full sense beats the linear rule.
-/

open Finset
namespace Bamdp
namespace LatentChecks
open Latent

section Best
variable {A O : Type*} [Fintype O] {L : Life A O} {F : ℕ → List (A × O) → ℝ} {π σ : ℕ → List (A × O) → A} [Fintype A] [Nonempty A]

theorem is_bellman : (∀ n h, L.write F n h (π n h) = 0 ∧ ∀ a, L.write F n h a ≤ 0) ↔ ∀ n h, F (n + 1) h = univ.sup' univ_nonempty (fun a => L.next h a (F n)) ∧ L.next h (π n h) (F n) = univ.sup' univ_nonempty fun a => L.next h a (F n) := by
  refine forall₂_congr fun n h => ⟨fun ⟨h1, h2⟩ => ?_, fun ⟨h1, h2⟩ => ⟨?_, fun a => ?_⟩⟩
  · have a1 : L.next h (π n h) (F n) = F (n + 1) h := sub_eq_zero.1 h1
    have a2 := le_sup' (fun a => L.next h a (F n)) (mem_univ (π n h))
    have a3 : univ.sup' univ_nonempty (fun a => L.next h a (F n)) ≤ F (n + 1) h := sup'_le _ _ fun a _ => sub_nonpos.1 (h2 a)
    exact ⟨le_antisymm (a1 ▸ a2) a3, le_antisymm a2 (a1 ▸ a3)⟩
  · rw [Life.write, h1, h2, sub_self]
  · rw [Life.write, h1]; exact sub_nonpos.2 (le_sup' (fun a => L.next h a (F n)) (mem_univ a))

/-- The memories that can come up in a life of `N` acts, whatever is done, with the acts left. -/
inductive Can (L : Life A O) (N : ℕ) : ℕ → List (A × O) → Prop
  | start : Can L N N []
  | step {n h} (a : A) (o : O) : Can L N (n + 1) h → L.q h a o ≠ 0 → Can L N n ((a, o) :: h)

omit [Fintype A] [Nonempty A] in
lemma next_can {N n : ℕ} {h : List (A × O)} (hc : Can L N (n + 1) h) (a : A) {F G : List (A × O) → ℝ} (hFG : ∀ h, Can L N n h → F h = G h) : L.next h a F = L.next h a G := by
  refine sum_congr rfl fun o _ => ?_
  by_cases hq : L.q h a o = 0
  · rw [hq, zero_mul, zero_mul]
  · rw [hFG _ (hc.step a o hq)]

theorem both_halves_can (h0 : ∀ h, F 0 h = 0) (N : ℕ) : (∀ n h, Can L N (n + 1) h → L.write F n h (π n h) = 0 ∧ ∀ a, L.write F n h a ≤ 0) ↔ ∀ n h, Can L N n h → F n h = L.best n h ∧ L.pay π n h = L.best n h := by
  constructor
  · intro H n
    induction n with
    | zero => exact fun h _ => ⟨h0 h, rfl⟩
    | succ n ih =>
      intro h hc
      obtain ⟨h1, h2⟩ := H n h hc
      have e : ∀ a, L.next h a (F n) = L.next h a (L.best n) := fun a => next_can hc a fun h hh => (ih h hh).1
      have h3 := le_sup' (fun a => L.next h a (L.best n)) (mem_univ (π n h))
      simp only [Life.write, e] at h1 h2
      have h4 : F (n + 1) h = L.best (n + 1) h := le_antisymm (by rw [Life.best]; linarith) (sup'_le _ _ fun a _ => by linarith [h2 a])
      refine ⟨h4, ?_⟩
      rw [Life.pay, next_can hc _ fun h hh => (ih h hh).2, ← h4]; linarith
  · intro H n h hc
    have e : ∀ a, L.next h a (F n) = L.next h a (L.best n) := fun a => next_can hc a fun h hh => (H n h hh).1
    refine ⟨?_, fun a => ?_⟩
    · rw [Life.write, e, (H _ h hc).1, ← (H _ h hc).2, Life.pay, next_can hc _ fun h hh => (H n h hh).2, sub_self]
    · rw [Life.write, e, (H _ h hc).1]; exact sub_nonpos.2 (le_sup' (fun a => L.next h a (L.best n)) (mem_univ a))

/-- Only two sums count: what is foreseeable on the own way must not be negative, and on a best policy's way not positive. -/
theorem ways_enough (h0 : ∀ h, F 0 h = 0) (hσ : ∀ n, L.pay σ n = L.best n) (n : ℕ) (h : List (A × O)) (own : 0 ≤ L.along π (fun n h => L.write F n h (π n h)) n h) (his : L.along σ (fun n h => L.write F n h (σ n h)) n h ≤ 0) : L.pay π n h = L.best n h := by
  have h1 := two_lives (L := L) h0 σ π n h
  rw [hσ] at h1
  exact le_antisymm (pay_le_best π n h) (by linarith)

theorem loss_is (hσ : ∀ n, L.pay σ n = L.best n) (n : ℕ) (h : List (A × O)) : L.best n h - L.pay π n h = L.along σ (fun n h => L.write (L.pay π) n h (σ n h)) n h := by
  have h1 := two_lives (L := L) (F := L.pay π) (fun _ => rfl) σ π n h
  have h2 : L.along π (fun n h => L.write (L.pay π) n h (π n h)) n h = 0 := by
    have : (fun (n : ℕ) (h : List (A × O)) => L.write (L.pay π) n h (π n h)) = fun _ _ => (0:ℝ) := by funext n h; exact sub_self _
    rw [this, along_const, mul_zero]
  rw [hσ, h2, sub_zero] at h1; exact h1
end Best

/-- One act only, so every latent acts as well as can be; a coin first, then pay by the coin. The latent that holds nothing merges histories of different worth. -/
theorem acts_alike : ∃ L : Life Unit Bool, (∀ π n, L.pay π n = L.best n) ∧ ¬ ∃ Q : ℕ → Unit → Unit → ℝ, Agrees L (fun _ => ()) Q := by
  let L : Life Unit Bool := ⟨fun _ _ _ => 1 / 2, fun h _ _ => if h = [((), true)] then 1 else 0, fun _ _ _ => by norm_num, fun _ _ => by simp⟩
  refine ⟨L, fun π n => ?_, fun hQ => ?_⟩
  · induction n with
    | zero => rfl
    | succ n ih => funext h; rw [Life.pay, ih, Life.best]; exact le_antisymm (le_sup' (fun a => L.next h a (L.best n)) (mem_univ _)) (sup'_le _ _ fun a _ => le_rfl)
  · have := (enough_iff (L := L) _).1 hQ 0 () [((), true)] [((), false)] rfl
    simp [Life.next, L, Life.best] at this

/-! ### Trying -/

section Try
variable {K : Type*} [DecidableEq K]

/-- What a learner of `never_tried` may go by. -/
def Learner (k : ℕ → K) (x : ℕ → (K → Bool) → Bool) : Prop := ∀ j b b', (∀ i < j, x i b = true → b (k i) = b' (k i)) → (∀ i < j, x i b = x i b') → x j b = x j b'

/-- The learner of `once_each`: a claim for a kind that is high till it was tried. Nothing is drawn. -/
def eager (k : ℕ → K) (j : ℕ) (b : K → Bool) : Bool := if k j ∈ (range j).image k then b (k j) else true

theorem high_claim (k : ℕ → K) : Learner k (eager k) := by
  intro j b b' h1 _
  unfold eager
  split_ifs with h
  · have hex : ∃ i, k i = k j ∧ i < j := by obtain ⟨i, hi, e⟩ := mem_image.1 h; exact ⟨i, e, mem_range.1 hi⟩
    classical
    obtain ⟨e, hj⟩ := Nat.find_spec hex
    have hf : eager k (Nat.find hex) b = true := by
      unfold eager; rw [ite_eq_right]
      intro hm; obtain ⟨i, hi, e'⟩ := mem_image.1 hm
      exact Nat.find_min hex (mem_range.1 hi) ⟨e'.trans e, (mem_range.1 hi).trans hj⟩
    have := h1 _ hj hf
    rwa [e] at this
  · rfl

/-- Kind `true` comes once, then only kind `false`. Kind `false` is tried exactly if kind `true` paid. -/
theorem from_others : ∃ (k : ℕ → Bool) (x : ℕ → (Bool → Bool) → Bool), Learner k x ∧ ∀ j > 0, k j = false ∧ ∀ b, x j b = b true := by
  refine ⟨fun j => decide (j = 0), fun j b => if j = 0 then true else b true, fun j b b' h1 _ => ?_, fun j hj => ⟨by simp; omega, fun b => by beta_reduce; rw [ite_eq_right (by omega)]⟩⟩
  by_cases hj : j = 0
  · simp [hj]
  · simp only [ite_eq_right hj]; simpa using h1 0 (by omega) (by simp)

/-- Two kinds, each met once, both good or both bad by one even chance, `g = c = 1`. Any two choices fixed beforehand lose 1 in the mean; trying the first and going by it loses 1/2. -/
theorem tied : (∀ y : Bool → Bool, ∑ w : Bool, (1 / 2 : ℝ) * ∑ κ, Moments.lost 1 1 (y κ) w = 1) ∧ ∑ w : Bool, (1 / 2 : ℝ) * (Moments.lost 1 1 true w + Moments.lost 1 1 w w) = 1 / 2 := by
  constructor
  · intro y; cases h1 : y true <;> cases h2 : y false <;> simp [Moments.lost, h1, h2] <;> norm_num
  · simp [Moments.lost]
end Try

/-! ### The size of a write -/

section Size
open Matrix
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P : Matrix k k ℝ} {φ : k → ℝ}

omit [DecidableEq k] in
theorem plain_sized (hs : 0 < Belief.spread v P φ) : (∃ α : ℝ, Belief.gain v P φ = α • φ) ↔ ∃ s : ℝ, P *ᵥ φ = s • φ := by
  constructor
  · rintro ⟨α, h⟩
    refine ⟨Belief.spread v P φ * α, ?_⟩
    have h3 := congrArg (Belief.spread v P φ • ·) h
    simpa only [Belief.gain, smul_smul, mul_inv_cancel₀ hs.ne', one_smul] using h3
  · rintro ⟨s, h⟩
    exact ⟨(Belief.spread v P φ)⁻¹ * s, by rw [Belief.gain, h, smul_smul]⟩

/-- What is wrong, `±1`, and noise, `±2`, all four cases alike. -/
def off (w : Bool × Bool) : ℝ := if w.1 then 1 else -1
/-- The error seen. -/
def err (w : Bool × Bool) : ℝ := off w + if w.2 then 2 else -2

/-- Doubt 1, noise 4, so the linear rule writes a fifth of the error. In the linear sense a write by the cube of the error leaves as little to foresee. And the error tells all: a write by its size leaves nothing wrong, the linear rule leaves 4/5 of the doubt. -/
theorem size_by_error : (∑ w, err w * (off w - 1 / 5 * err w) = 0) ∧ (∑ w, err w * (off w - 1 / 41 * err w ^ 3) = 0) ∧ (∃ f : ℝ → ℝ, ∀ w, off w - f (err w) = 0) ∧ (∑ w, (1 / 4 : ℝ) * (off w - 1 / 5 * err w) ^ 2 = 4 / 5) := by
  refine ⟨?_, ?_, ⟨fun x => if x = 3 ∨ x = -1 then 1 else -1, ?_⟩, ?_⟩
  · simp [Fintype.sum_prod_type, off, err]; norm_num
  · simp [Fintype.sum_prod_type, off, err]; norm_num
  · rintro ⟨_ | _, _ | _⟩ <;> norm_num [off, err]
  · simp [Fintype.sum_prod_type, off, err]; norm_num
end Size

end LatentChecks
end Bamdp

#print axioms Bamdp.LatentChecks.is_bellman
#print axioms Bamdp.LatentChecks.both_halves_can
#print axioms Bamdp.LatentChecks.ways_enough
#print axioms Bamdp.LatentChecks.loss_is
#print axioms Bamdp.LatentChecks.acts_alike
#print axioms Bamdp.LatentChecks.high_claim
#print axioms Bamdp.LatentChecks.from_others
#print axioms Bamdp.LatentChecks.tied
#print axioms Bamdp.LatentChecks.plain_sized
#print axioms Bamdp.LatentChecks.size_by_error
