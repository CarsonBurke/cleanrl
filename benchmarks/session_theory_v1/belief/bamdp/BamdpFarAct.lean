import BamdpFar
import BamdpLoops

/-!
# Acts chosen by the claims

A body without chance, no discount.

* `lacks`: a life lacks the sum of what its acts are short of the best. `mistakes_are_left`: to the state its own mistakes are noise with one sign; along one stream their sum is that lack, but for the first act's.
* `reset_spread`, `ends_free`: ends of episodes cost nothing; a mistake costs at most the pay of an act and the spread of worth between places, whatever is left of the life. `ends_free` takes that spread as given; `reset_spread` gives it for places as many acts from the reset, which is what two acts at one place lead to.
* `stale`: plain links with acts best by the claims can lose half of all pay for ever, whatever the start of at least the most there is: the reach carries a poor second act back to the first.

What it doesn't say: `stale` has keys all apart, no noise and `v = 0`; with `v > 0` a start high enough against it may get out; a key that shows what is known would let the claim be read anew.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarAct
open Finset LifeList Far

/-! ### A life without cuts -/

section Life
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- What the act `a` at `x`, with `n` acts to follow, is short of the best. -/
noncomputable def short (f : S → A → S) (r : S → A → ℝ) (n : ℕ) (x : S) (a : A) : ℝ := Loops.best f r (n + 1) x - (r x a + Loops.best f r n (f x a))

lemma short_nonneg (n : ℕ) (x : S) (a : A) : 0 ≤ short f r n x a := sub_nonneg.2 (Loops.best_act n x a)

/-- **A life lacks what its acts are short of the best, and nothing else.** One stream of `n` acts from `s 0`; the ends of episodes are acts like any other. -/
theorem lacks {s : ℕ → S} {a : ℕ → A} (way : ∀ t, s (t + 1) = f (s t) (a t)) (N : ℕ) : ∀ n ≤ N, Loops.best f r N (s 0) - ∑ t ∈ range n, r (s t) (a t) = ∑ t ∈ range n, short f r (N - (t + 1)) (s t) (a t) + Loops.best f r (N - n) (s n)
  | 0, _ => by simp
  | n + 1, h => by
    have ih := lacks way N n (by omega)
    rw [sum_range_succ, sum_range_succ, short, way n, show N - (n + 1) + 1 = N - n by omega]; linarith

/-- **What an act chosen by claims does to the record**: if `θ` are right weights for the best life, the link from act `t` to the next leaves over just what the *next* act is short of the best. So for the state its own mistakes are noise with one sign. Where links are written across the ends of episodes too, their sum is the loss of the life but for its first act, which no link reads; where they aren't, the first act of each episode is left out. -/
theorem mistakes_are_left {k : Type*} [Fintype k] {key : ℕ → k → ℝ} {θ : k → ℝ} {s : ℕ → S} {a : ℕ → A} (way : ∀ t, s (t + 1) = f (s t) (a t)) {N t : ℕ} (ht : t + 1 < N)
    (right : ∀ t < N, key t ⬝ᵥ θ = r (s t) (a t) + Loops.best f r (N - (t + 1)) (s (t + 1))) :
    r (s t) (a t) - (key t - key (t + 1)) ⬝ᵥ θ = -short f r (N - (t + 1 + 1)) (s (t + 1)) (a (t + 1)) := by
  rw [sub_dotProduct, right t (by omega), right (t + 1) ht, short, ← way (t + 1), show N - (t + 1 + 1) + 1 = N - (t + 1) by omega]; ring

/-- All acts from `x` lead to `z` in `m` steps, as a reset does. -/
def Comes (f : S → A → S) : ℕ → S → S → Prop
  | 0, x, z => x = z
  | m + 1, x, z => ∀ a, Comes f m (f x a) z

lemma comes_best (h : ∀ x a, 0 ≤ r x a ∧ r x a ≤ H) (n : ℕ) {z : S} : ∀ (m : ℕ) (x : S), Comes f m x z → Loops.best f r n z ≤ Loops.best f r (m + n) x ∧ Loops.best f r (m + n) x ≤ m * H + Loops.best f r n z
  | 0, x, hx => by rw [show x = z from hx]; simp
  | m + 1, x, hx => by
    have ih := fun a => comes_best h n m (f x a) (hx a)
    rw [show m + 1 + n = m + n + 1 by ring]
    constructor
    · obtain ⟨a⟩ := ‹Nonempty A›
      have := Loops.best_act (f := f) (r := r) (m + n) x a
      linarith [(ih a).1, (h x a).1]
    · refine sup'_le _ _ fun a _ => ?_
      push_cast; linarith [(ih a).2, (h x a).2]

/-- **A reset bounds how much places differ in worth**, by the pay of the acts until it comes, whatever is left of the life. -/
theorem reset_spread (h : ∀ x a, 0 ≤ r x a ∧ r x a ≤ H) (n : ℕ) {m : ℕ} {x y z : S} (hx : Comes f m x z) (hy : Comes f m y z) : |Loops.best f r (m + n) x - Loops.best f r (m + n) y| ≤ m * H := by
  have h1 := comes_best h n m x hx
  have h2 := comes_best h n m y hy
  exact abs_le.2 ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩

/-- **Ends cost nothing.** If places differ in worth by at most `D`, a life lacks at most `H + D` for each act that isn't best. The number of cuts isn't in it, nor how long the claims look. -/
theorem ends_free (h : ∀ x a, 0 ≤ r x a ∧ r x a ≤ H) {D : ℝ} (even : ∀ n x y, Loops.best f r n x ≤ Loops.best f r n y + D) {s : ℕ → S} {a : ℕ → A} (way : ∀ t, s (t + 1) = f (s t) (a t)) (N : ℕ) [DecidablePred fun t => 0 < short f r (N - (t + 1)) (s t) (a t)] :
    Loops.best f r N (s 0) - ∑ t ∈ range N, r (s t) (a t) ≤ #{t ∈ range N | 0 < short f r (N - (t + 1)) (s t) (a t)} * (H + D) := by
  have e := lacks (r := r) way N N le_rfl
  rw [Nat.sub_self, Loops.best, add_zero] at e
  have up : ∀ n x b, short f r n x b ≤ H + D := fun n x b => by
    have : Loops.best f r (n + 1) x ≤ H + (Loops.best f r n (f x b) + D) := sup'_le _ _ fun c _ => add_le_add (h x c).2 (even n _ _)
    rw [short]; linarith [(h x b).1]
  rw [e, ← nsmul_eq_mul, ← sum_const, sum_filter]
  refine sum_le_sum fun t _ => ?_
  split_ifs with g
  · exact up _ _ _
  · exact not_lt.1 g
end Life

/-! ### The far reach carries a mistake back -/

section Stale

lemma stepP_apply {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {φ : k → ℝ} {P : Matrix k k ℝ} (sym : ∀ i j, P i j = P j i) (i j : k) : Belief.stepP v φ P i j = P i j - Belief.gain v P φ i * (P *ᵥ φ) j := by
  have h6 : (vecMulVec (Belief.gain v P φ) φ * P) i j = Belief.gain v P φ i * (P *ᵥ φ) j := by
    rw [vecMulVec_mul, vecMulVec_apply, vecMul, mulVec, dotProduct, dotProduct]
    congr 1; exact sum_congr rfl fun l _ => by rw [sym l j, mul_comm]
  rw [Belief.stepP, Belief.kda, Matrix.add_apply, Matrix.sub_mul, Matrix.one_mul, Matrix.sub_apply, h6, vecMulVec_apply, Pi.zero_apply, mul_zero, add_zero]

/-- Four keys, all apart: at the start (`false`) and at the second place (`true`), two acts each. -/
abbrev Key := Bool × Bool

/-- One write of the state: weights and doubt. Pays without noise. -/
noncomputable def put (d : Key → ℝ) (p : ℝ) (m : (Key → ℝ) × Matrix Key Key ℝ) : (Key → ℝ) × Matrix Key Key ℝ := (m.1 + (p - d ⬝ᵥ m.1) • Belief.gain 0 m.2 d, Belief.stepP 0 d m.2)

/-- One trip in the world `i`, `j`. At the start act `i` leads to the second place and pays nothing; the other ends the trip and pays 1/2. At the second place act `j` pays nothing and the other 1. Acts are best by the claims (`top`), and every link is written, along the doubt, as it is lived. -/
noncomputable def trip (top : (Bool → ℝ) → Bool) (i j : Bool) (m : (Key → ℝ) × Matrix Key Key ℝ) : ((Key → ℝ) × Matrix Key Key ℝ) × ℝ :=
  let a := top fun c => m.1 (false, c)
  if a = i then
    let b := top fun c => m.1 (true, c)
    let p : ℝ := if b = j then 0 else 1
    (put (Pi.single (true, b) 1) p (put (Pi.single (false, a) 1 - Pi.single (true, b) 1) 0 m), p)
  else (put (Pi.single (false, a) 1) (1 / 2) m, 1 / 2)

/-- The state before trip `n`. -/
noncomputable def state (top : (Bool → ℝ) → Bool) (i j : Bool) (w : Key → ℝ) : ℕ → (Key → ℝ) × Matrix Key Key ℝ
  | 0 => (w, 1)
  | n + 1 => (trip top i j (state top i j w n)).1

lemma put_two {a b : Key} (hab : a ≠ b) (w : Key → ℝ) : put (Pi.single b 1) 0 (put (Pi.single a 1 - Pi.single b 1) 0 (w, 1)) = (fun c => if c = a ∨ c = b then 0 else w c, diagonal fun c => if c = a ∨ c = b then 0 else 1) := by
  set d : Key → ℝ := Pi.single a 1 - Pi.single b 1 with hd
  have da : d a = 1 := by simp [hd, hab]
  have db : d b = -1 := by simp [hd, hab.symm]
  have dc : ∀ c, d c = (if c = a then 1 else 0) - if c = b then 1 else 0 := fun c => by simp [hd, Pi.single_apply]
  have hS : Belief.spread 0 (1 : Matrix Key Key ℝ) d = 2 := by
    rw [Belief.spread, one_mulVec]; conv_lhs => rw [show d ⬝ᵥ d = d ⬝ᵥ (Pi.single a 1 - Pi.single b 1) from rfl]
    rw [dotProduct_sub, dotProduct_single, dotProduct_single, da, db]; norm_num
  have hg : Belief.gain 0 (1 : Matrix Key Key ℝ) d = (2:ℝ)⁻¹ • d := by rw [Belief.gain, hS, one_mulVec]
  have hP : ∀ c e, Belief.stepP 0 d (1 : Matrix Key Key ℝ) c e = (if c = e then 1 else 0) - 2⁻¹ * d c * d e := fun c e => by
    rw [stepP_apply (fun c e => by simp only [Matrix.one_apply, eq_comm]), hg, one_mulVec, Matrix.one_apply, Pi.smul_apply, smul_eq_mul]
  set P := Belief.stepP 0 d (1 : Matrix Key Key ℝ) with hPd
  have hPb : ∀ c, (P *ᵥ Pi.single b 1) c = 2⁻¹ * ((if c = a then 1 else 0) + if c = b then 1 else 0) := fun c => by
    rw [mulVec_single, MulOpposite.op_one, one_smul, col_apply, hP, db, dc]; split_ifs <;> norm_num
  have hS2 : Belief.spread 0 P (Pi.single b 1) = 2⁻¹ := by rw [Belief.spread, single_one_dotProduct, hPb]; simp [hab.symm]
  have hg2 : ∀ c, Belief.gain 0 P (Pi.single b 1) c = (if c = a then 1 else 0) + if c = b then 1 else 0 := fun c => by
    rw [Belief.gain, hS2, Pi.smul_apply, hPb, smul_eq_mul]; ring
  have sym : ∀ c e, P c e = P e c := fun c e => by rw [hP, hP]; simp only [eq_comm (a := c)]; ring
  have dw : d ⬝ᵥ w = w a - w b := by rw [hd, sub_dotProduct, single_one_dotProduct, single_one_dotProduct]
  refine Prod.ext ?_ ?_
  · funext c
    simp only [put, hg, single_one_dotProduct, Pi.add_apply, Pi.smul_apply, smul_eq_mul, dw]
    rw [← hPd, hg2, dc, db]
    by_cases h1 : c = a
    · subst h1; simp [hab] <;> ring
    · by_cases h2 : c = b
      · subst h2; simp [h1] <;> ring
      · simp [h1, h2]
  · ext c e
    simp only [put]
    rw [← hPd, stepP_apply sym, hg2, hPb, hP, dc, dc, diagonal_apply]
    have hba := hab.symm
    by_cases h5 : c = e
    · subst h5
      by_cases h1 : c = a
      · subst h1; simp [hab]; norm_num
      · by_cases h2 : c = b
        · subst h2; simp [h1]; norm_num
        · simp [h1, h2]
    · simp only [h5, ite_false]
      by_cases h1 : c = a
      · have h3 : e ≠ a := fun g => h5 (h1.trans g.symm)
        have h2 : c ≠ b := fun g => hab (h1.symm.trans g)
        by_cases h4 : e = b <;> simp [h1, h3, h4, hab, hba] <;> norm_num
      · by_cases h2 : c = b
        · have h4 : e ≠ b := fun g => h5 (h2.trans g.symm)
          by_cases h3 : e = a <;> simp [h2, h3, h4, hab, hba] <;> norm_num
        · simp [h1, h2]

lemma put_one {a : Key} {w : Key → ℝ} {δ : Key → ℝ} {p : ℝ} (h : δ a = 1 ∨ δ a = 0 ∧ w a = p) : put (Pi.single a 1) p (w, diagonal δ) = (Function.update w a p, diagonal (Function.update δ a 0)) := by
  have hP : ∀ c, (diagonal δ *ᵥ Pi.single a 1) c = if c = a then δ a else 0 := fun c => by
    rw [mulVec_single, MulOpposite.op_one, one_smul, col_apply, diagonal_apply]; split_ifs with g; exacts [by rw [g], rfl]
  have hS : Belief.spread 0 (diagonal δ) (Pi.single a 1) = δ a := by rw [Belief.spread, single_one_dotProduct, hP]; simp
  have hg : ∀ c, Belief.gain 0 (diagonal δ) (Pi.single a 1) c = if c = a then (δ a)⁻¹ * δ a else 0 := fun c => by
    rw [Belief.gain, hS, Pi.smul_apply, hP, smul_eq_mul]; split_ifs <;> simp
  refine Prod.ext ?_ ?_
  · funext c
    simp only [put, Pi.add_apply, Pi.smul_apply, smul_eq_mul, single_one_dotProduct, hg, Function.update_apply]
    by_cases g : c = a
    · subst g; rcases h with h | ⟨h, h'⟩ <;> simp [h, *]
    · simp [g]
  · ext c e
    simp only [put]
    rw [stepP_apply (fun c e => by by_cases g : c = e; · rw [g]
                                   · rw [diagonal_apply_ne _ g, diagonal_apply_ne _ (Ne.symm g)]), hg, hP, diagonal_apply, diagonal_apply, Function.update_apply]
    by_cases g : c = a <;> by_cases g2 : e = a <;> by_cases g3 : c = e <;> rcases h with h | ⟨h, h'⟩ <;> simp_all

/-- **However high the claims start, the reach can shut a learner out for good.** The learner writes every link along the doubt, acts by its claims, and sees only what its acts did. For every way to break ties and every start with claims of at least 1, the most there is, there is a world without chance where its first trip pays 0 and every later one 1/2, for ever, though 1 a trip can be had: a poor second act is carried back to the first, and the good second act is never tried. -/
theorem stale (top : (Bool → ℝ) → Bool) (ht : ∀ (W : Bool → ℝ) c, W c ≤ W (top W)) (w : Key → ℝ) (high : ∀ c, 1 ≤ w c) :
    ∃ i j, (trip top i j (state top i j w 0)).2 = 0 ∧ ∀ n, (trip top i j (state top i j w (n + 1))).2 = 1 / 2 := by
  set i := top fun c => w (false, c) with hi
  set j := top fun c => w (true, c) with hj
  refine ⟨i, j, by simp [trip, state, ← hi, ← hj], ?_⟩
  have s1 : state top i j w 1 = (fun c => if c = (false, i) ∨ c = (true, j) then 0 else w c, diagonal fun c => if c = (false, i) ∨ c = (true, j) then 0 else 1) := by
    have : state top i j w 1 = put (Pi.single (true, j) 1) 0 (put (Pi.single (false, i) 1 - Pi.single (true, j) 1) 0 (w, 1)) := by simp [state, trip, ← hi, ← hj]
    rw [this, put_two (by simp)]
  have other : ∀ m : (Key → ℝ) × Matrix Key Key ℝ, m.1 (false, i) < m.1 (false, !i) → top (fun c => m.1 (false, c)) = !i := fun m h => by
    have h1 := ht (fun c => m.1 (false, c)) (!i)
    by_contra g
    have : top (fun c => m.1 (false, c)) = i := by revert g; cases top (fun c => m.1 (false, c)) <;> cases i <;> simp
    simp only [this] at h1; exact absurd h (not_lt.2 h1)
  have go : ∀ m : (Key → ℝ) × Matrix Key Key ℝ, m.1 (false, i) < m.1 (false, !i) → trip top i j m = (put (Pi.single (false, !i) 1) (1 / 2) m, 1 / 2) := fun m h => by
    simp only [trip, other m h]; rw [ite_eq_right (by simp)]
  have key : ∀ n, ∃ W δ, state top i j w (n + 1) = (W, diagonal δ) ∧ W (false, i) = 0 ∧ 0 < W (false, !i) ∧ (δ (false, !i) = 1 ∨ δ (false, !i) = 0 ∧ W (false, !i) = 1 / 2) := fun n => by
    induction n with
    | zero => exact ⟨_, _, s1, by simp, by simp; linarith [high (false, !i)], by simp⟩
    | succ n ih =>
      obtain ⟨W, δ, e, h0, h1, h2⟩ := ih
      refine ⟨Function.update W (false, !i) (1 / 2), Function.update δ (false, !i) 0, ?_, ?_, by simp, .inr (by simp)⟩
      · rw [state, e, go _ (by simpa [h0] using h1), put_one h2]
      · rw [Function.update_of_ne (by simp), h0]
  intro n
  obtain ⟨W, δ, e, h0, h1, _⟩ := key n
  rw [e, go _ (by simpa [h0] using h1)]
end Stale

end FarAct
end Bamdp

#print axioms Bamdp.FarAct.lacks
#print axioms Bamdp.FarAct.mistakes_are_left
#print axioms Bamdp.FarAct.reset_spread
#print axioms Bamdp.FarAct.ends_free
#print axioms Bamdp.FarAct.stale
