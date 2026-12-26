import BamdpKeyPrice
import BamdpOnRecord
import BamdpReturn

/-!
# What the record can and can't say, and what a drift needs: checks by an independent reader

* `on_average`: over what is known beforehand of bodies, a rule that reads the record exists that no other rule of the record beats. So a score of the record does rank keys once a weight on bodies is given.
* `evens_out`: in the two bodies of `any_score`, equally likely, all choices bring the same. That example says there is nothing to know there, not that scores rank wrongly.
* `near`: if pay can't change faster than `L` with place and act, the record binds the pay of a life by how far it runs from lived acts. `either_way` has no such bound.
* `where_it_leads`: with the law of pay known, what isn't known is where an act leads, and that is enough for either order.
* `one_reacts`: `either_way` needs lives that aren't led by pay. A learner that reacts loses at most one act, whatever the pay.
* `any_order`: `way` is the same for any order of the links. `KeyPrice.whole` doesn't say so by itself.
* `on_the_way`: foretelling by all keys, each weighed by how it did so far, costs just what `all_at_once` bounds.
* `moves_so`, `must_shrink`, `below_nothing`, `walks_off`, `hope_any`: about `BamdpReturn`.
-/

namespace Bamdp
namespace RecordChecks
open Finset Matrix

/-- `b` bodies, `π` their weights, `rec` what each leaves on record, `pay b k` what keys `k` bring in it. -/
theorem on_average {B R K : Type*} [Fintype B] [Fintype R] [DecidableEq R] [Fintype K] [Nonempty K] (π : B → ℝ) (rec : B → R) (pay : B → K → ℝ) :
    ∃ score : R → K → ℝ, ∃ pick : R → K, (∀ r k, score r k ≤ score r (pick r)) ∧ ∀ other : R → K, ∑ b, π b * pay b (other (rec b)) ≤ ∑ b, π b * pay b (pick (rec b)) := by
  let score : R → K → ℝ := fun r k => ∑ b with rec b = r, π b * pay b k
  have h := fun r => exists_max_image univ (score r) univ_nonempty
  choose pick _ hp using h
  refine ⟨score, pick, fun r k => hp r k (mem_univ k), fun other => ?_⟩
  have e : ∀ g : R → K, ∑ b, π b * pay b (g (rec b)) = ∑ r, score r (g r) := fun g => by
    rw [← sum_fiberwise univ rec]
    exact sum_congr rfl fun r _ => sum_congr rfl fun b hb => by rw [(mem_filter.1 hb).2]
  rw [e, e]; exact sum_le_sum fun r _ => hp r _ (mem_univ _)

/-- The two bodies of `any_score`. -/
theorem evens_out (H : ℝ) (k : Bool) : ∑ g : Bool, (if k = g then H else 0) = H := by cases k <;> simp

section Lives
variable {S A M : Type*} [DecidableEq S] [DecidableEq A] {f : S → A → S} {r r' : S → A → ℝ} {w : M → S → A → ℝ → S → M} {a : M → S → A}

omit [DecidableEq S] [DecidableEq A] in
lemma same_way (still : ∀ m s b x y s', w m s b x s' = w m s b y s') (m : M) (s : S) (t : ℕ) : OnRecord.at' f r' w a m s t = OnRecord.at' f r w a m s t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [OnRecord.at', ih]; rw [still]

/-- Pay that is `L`-smooth in place and act, in both bodies; `far t` is how far the act at `t` is from some lived one. -/
theorem near (dist : S × A → S × A → ℝ) {L : ℝ} (still : ∀ m s b x y s', w m s b x s' = w m s b y s') (R : Set (S × A)) (same : ∀ y ∈ R, r' y.1 y.2 = r y.1 y.2)
    (hr : ∀ y z, |r y.1 y.2 - r z.1 z.2| ≤ L * dist y z) (hr' : ∀ y z, |r' y.1 y.2 - r' z.1 z.2| ≤ L * dist y z)
    (m : M) (s : S) (n : ℕ) (far : ℕ → ℝ) (close : ∀ t < n, ∃ y ∈ R, L * dist (OnRecord.did f r w a m s t) y ≤ L * far t) :
    |OnRecord.pay f r' w a m s n - OnRecord.pay f r w a m s n| ≤ 2 * L * ∑ t ∈ range n, far t := by
  have e : ∀ t, OnRecord.did f r' w a m s t = OnRecord.did f r w a m s t := fun t => by simp only [OnRecord.did, same_way (r := r) still]
  simp only [OnRecord.pay, e]
  rw [← sum_sub_distrib, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun t ht => ?_)
  obtain ⟨y, hy, hd⟩ := close t (mem_range.1 ht)
  have h1 := hr (OnRecord.did f r w a m s t) y
  have h2 := hr' (OnRecord.did f r w a m s t) y
  have h3 := same y hy
  rw [abs_le] at h1 h2 ⊢
  constructor <;> linarith
end Lives

/-- Places: `none` the start, `some b` left again by no act; pay is known: 1 for each act at `some true`. Nothing but the start is lived. Where act `true` leads there differs; the lives "always `true`" and "always `false`" come out in either order. -/
theorem where_it_leads (n : ℕ) :
    let r : Option Bool → Bool → ℝ := fun s _ => if s = some true then 1 else 0
    let f : Bool → Option Bool → Bool → Option Bool := fun g s b => match s with | none => some (b == g) | some c => some c
    let life : Bool → Bool → ℝ := fun g b => OnRecord.pay (f g) r (fun (_ : Unit) _ _ _ _ => ()) (fun _ _ => b) () none (n + 1)
    ∀ g, life g g = n ∧ life g (!g) = 0 := by
  intro r f life g
  have h : ∀ b t, (OnRecord.at' (f g) r (fun (_ : Unit) _ _ _ _ => ()) (fun _ _ => b) () none (t + 1)).2 = some (b == g) := fun b t => by
    induction t with
    | zero => rfl
    | succ t ih => change f g (OnRecord.at' (f g) r (fun (_ : Unit) _ _ _ _ => ()) (fun _ _ => b) () none (t + 1)).2 b = _; rw [ih]
  constructor
  · simp only [life, OnRecord.pay, OnRecord.did]; rw [sum_range_succ']; simp only [h]; simp [r, OnRecord.at']
  · simp only [life, OnRecord.pay, OnRecord.did]; rw [sum_range_succ']; simp only [h]; simp [r, OnRecord.at']

/-- One place, two acts: `false` lived, pays 0; `true` never, pays `c`. A learner that does `true` once and goes on with what paid more gets `c + n max(c, 0)`, where staying gets 0: no body puts it below staying by more than one act's pay. -/
theorem one_reacts (c : ℝ) (n : ℕ) :
    let r : Unit → Bool → ℝ := fun _ b => if b then c else 0
    let life := OnRecord.pay (fun _ _ => ()) r (fun (_ : Option ℝ) _ b x _ => if b then some x else some 0) (fun m _ => match m with | none => true | some x => decide (0 < x)) none () (n + 1)
    life = c + n * max c 0 := by
  intro r life
  have h : ∀ t, r () (OnRecord.did (fun _ _ => ()) r (fun (_ : Option ℝ) _ b x _ => if b then some x else some 0) (fun m _ => match m with | none => true | some x => decide (0 < x)) none () (t + 1)).2 = max c 0 ∧
      (OnRecord.at' (fun _ _ => ()) r (fun (_ : Option ℝ) _ b x _ => if b then some x else some 0) (fun m _ => match m with | none => true | some x => decide (0 < x)) none () (t + 1)).1 = some (if t = 0 then c else max c 0) := fun t => by
    induction t with
    | zero =>
      rcases lt_or_ge 0 c with hc | hc
      · rw [max_eq_left hc.le]; simp [OnRecord.did, OnRecord.at', r, hc]
      · rw [max_eq_right hc]; simp [OnRecord.did, OnRecord.at', r, not_lt.2 hc]
    | succ t ih =>
      have h2 := ih.2
      rcases lt_or_ge 0 c with hc | hc
      · have m1 : max c 0 = c := max_eq_left hc.le
        rw [m1] at h2 ⊢
        have h3 : (OnRecord.at' (fun _ _ => ()) r (fun (_ : Option ℝ) _ b x _ => if b then some x else some 0) (fun m _ => match m with | none => true | some x => decide (0 < x)) none () (t + 2)).1 = some c := by
          rw [OnRecord.at']; simp only [h2]; simp [r, hc]
        exact ⟨by simp only [OnRecord.did, h3]; simp [r, hc], by rw [h3]; simp⟩
      · have m1 : max c 0 = 0 := max_eq_right hc
        rw [m1] at h2 ⊢
        have h3 : (OnRecord.at' (fun _ _ => ()) r (fun (_ : Option ℝ) _ b x _ => if b then some x else some 0) (fun m _ => match m with | none => true | some x => decide (0 < x)) none () (t + 2)).1 = some 0 := by
          rw [OnRecord.at']; simp only [h2]; split_ifs <;> simp_all [not_lt.2]
        exact ⟨by simp only [OnRecord.did, h3]; simp [r], by rw [h3]; simp⟩
  simp only [life, OnRecord.pay]
  rw [sum_range_succ', sum_congr rfl fun t _ => (h t).1]
  simp [OnRecord.did, OnRecord.at', r]; ring

section Order
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {S0 : k → ℝ} {φ : ℕ → k → ℝ} {y : ℕ → ℝ}

lemma sum_order (σ : Equiv.Perm ℕ) (N : ℕ) (hσ : ∀ t, t < N ↔ σ t < N) {E : Type*} [AddCommMonoid E] (g : ℕ → E) : ∑ t ∈ range N, g (σ t) = ∑ t ∈ range N, g t :=
  sum_equiv σ (fun t => by simpa using hσ t) fun _ _ => rfl

lemma cov_order (hv : 0 < v) (hP : P0.PosDef) (σ : Equiv.Perm ℕ) (N : ℕ) (hσ : ∀ t, t < N ↔ σ t < N) : LifeList.cov v P0 (φ ∘ σ) N = LifeList.cov v P0 φ N := by
  have h1 := LifeList.cov_pos (φ := φ) hv hP N
  have h2 := LifeList.cov_pos (φ := φ ∘ σ) hv hP N
  have e : (LifeList.cov v P0 (φ ∘ σ) N)⁻¹ = (LifeList.cov v P0 φ N)⁻¹ := ext_of_mulVec_single fun i => by
    rw [Far.sure hv hP, Far.sure hv hP]; congr 2; exact sum_order σ N hσ fun t => (φ t ⬝ᵥ Pi.single i 1) • φ t
  rw [← nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 h2.isUnit), e, nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 h1.isUnit)]

/-- **The order of the links doesn't matter** to the cost of telling pay. -/
theorem any_order (hv : 0 < v) (hP : P0.PosDef) (σ : Equiv.Perm ℕ) (N : ℕ) (hσ : ∀ t, t < N ↔ σ t < N) : KeyPrice.way v P0 S0 (φ ∘ σ) (y ∘ σ) N = KeyPrice.way v P0 S0 φ y N := by
  have h1 := Stack.errors_least (S0 := S0) (φ := φ) (y := y) hv hP N
  have h2 := Stack.errors_least (S0 := S0) (φ := φ ∘ σ) (y := y ∘ σ) hv hP N
  have e : (fun w => Belief.energy P0 S0 w + v⁻¹ * ∑ t ∈ range N, ((y ∘ σ) t - (φ ∘ σ) t ⬝ᵥ w) ^ 2) = fun w => Belief.energy P0 S0 w + v⁻¹ * ∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2 := by
    funext w; congr 2; exact sum_order σ N hσ fun t => (y t - φ t ⬝ᵥ w) ^ 2
  rw [e] at h2
  have e1 := h2.unique h1
  have a := KeyPrice.whole (S0 := S0) (φ := φ) (y := y) hv hP S0 N
  have b := KeyPrice.whole (S0 := S0) (φ := φ ∘ σ) (y := y ∘ σ) hv hP S0 N
  have c := Stack.errors_eq (S0 := S0) (φ := φ) (y := y) hv hP S0 N
  have d := Stack.errors_eq (S0 := S0) (φ := φ ∘ σ) (y := y ∘ σ) hv hP S0 N
  rw [cov_order hv hP σ N hσ] at b d
  linarith
end Order

/-- `l t i` is what key `i` pays to tell the pay at `t`. The mixture tells it with the weights the keys have earned so far. -/
theorem on_the_way {ι : Type*} [Fintype ι] [Nonempty ι] (l : ℕ → ι → ℝ) (π : ι → ℝ) (hπ : ∀ i, 0 < π i) (one : ∑ i, π i = 1) (N : ℕ) :
    let sofar : ℕ → ι → ℝ := fun t i => π i * Real.exp (-(∑ s ∈ range t, l s i) / 2)
    ∑ t ∈ range N, -2 * Real.log (∑ i, sofar t i / (∑ j, sofar t j) * Real.exp (-l t i / 2)) = -2 * Real.log (∑ i, π i * Real.exp (-(∑ s ∈ range N, l s i) / 2)) := by
  intro sofar
  have pos : ∀ t, 0 < ∑ j, sofar t j := fun t => sum_pos (fun i _ => mul_pos (hπ i) (Real.exp_pos _)) univ_nonempty
  have step : ∀ t, ∑ i, sofar t i / (∑ j, sofar t j) * Real.exp (-l t i / 2) = (∑ j, sofar (t + 1) j) / ∑ j, sofar t j := fun t => by
    rw [sum_div]; refine sum_congr rfl fun i _ => ?_
    simp only [sofar]
    rw [sum_range_succ, div_mul_eq_mul_div, mul_assoc, ← Real.exp_add]; congr 3; ring
  induction N with
  | zero => simp [one]
  | succ N ih => rw [sum_range_succ, ih, step, Real.log_div (pos _).ne' (pos _).ne']; simp only [sofar]; ring

section Drift
open WriteRule Filter Topology
open scoped InnerProductSpace
variable {k E : Type*} [Fintype k] [DecidableEq k] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable (A P0 : Matrix k k ℝ) (w0 : k → ℝ)

/-- **Any news**: the exact doubt after a move is `A P Aᵀ + Q`. It goes back to that at birth only for `Q = P0 - A P0 Aᵀ`. -/
theorem moves_so {P Q : Matrix k k ℝ} {D W : k → E} (hD : Doubt P D) (hW : Doubt Q W) (h : ∀ i j, ⟪D i, W j⟫_ℝ = 0) : Doubt (A * P * Aᵀ + Q) (Return.moved A D W) := by
  intro i j
  have c1 : ⟪ask (A i) D, W j⟫_ℝ = 0 := by simp only [ask, sum_inner, real_inner_smul_left, h, mul_zero, Finset.sum_const_zero]
  have c2 : ⟪W i, ask (A j) D⟫_ℝ = 0 := by simp only [ask, inner_sum, real_inner_smul_right, real_inner_comm, h, mul_zero, Finset.sum_const_zero]
  have c3 : ⟪ask (A i) D, ask (A j) D⟫_ℝ = (A * P * Aᵀ) i j := by
    have sym : ∀ a b, P a b = P b a := fun a b => by rw [← hD a b, ← hD b a, real_inner_comm]
    have r : (A * P * Aᵀ) i j = ∑ l, (∑ a, A i a * P a l) * A j l := by simp only [Matrix.mul_apply, Matrix.transpose_apply]
    refine (ask_inner (fun l => A j l) D _).trans (Eq.trans (Finset.sum_congr rfl fun l _ => ?_) r.symm)
    refine (congrArg (A j l * ·) ((doubt_ask hD (fun a => A i a) l).trans ?_)).trans (mul_comm _ _)
    exact Finset.sum_congr rfl fun a _ => (congrArg (· * A i a) (sym l a)).trans (mul_comm _ _)
  rw [Return.moved, Return.moved, inner_add_left, inner_add_right, inner_add_right, c1, c2, c3, hW i j, Matrix.add_apply]; ring

/-- **What `still_right` asks for without saying so**: news of that size exist only if `A` stretches no direction, by the doubt at birth. -/
theorem must_shrink {W : k → E} (hW : Doubt (P0 - A * P0 * Aᵀ) W) (x : k → ℝ) : (x ᵥ* A) ⬝ᵥ P0 *ᵥ (x ᵥ* A) ≤ x ⬝ᵥ P0 *ᵥ x := by
  have h := doubt_sq hW x
  have h0 : 0 ≤ ⟪ask x W, ask x W⟫_ℝ := real_inner_self_nonneg
  rw [h, sub_mulVec, dotProduct_sub, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x A, mulVec_transpose] at h0
  linarith

/-- Without that, `never_more` still holds and the doubt falls below nothing. -/
theorem below_nothing : Return.widen (2 : Matrix Unit Unit ℝ) 1 0 () () = -3 := by
  simp [Return.widen, Matrix.mul_apply, Matrix.ofNat_apply]; norm_num

/-- **A thing that walks and isn't drawn back**: `A = 1`, news `Q`. The doubt is `P0 + n Q`, past any bound, and the claim stays. So "the filter for a thing that moves goes back to birth" is about one kind of moving. -/
theorem walks_off (P0 Q : ℝ) (n : ℕ) : (fun P => 1 * P * 1 + Q)^[n] P0 = P0 + n * Q := by
  induction n with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', ih]; push_cast; ring

/-- **Hope comes back along every direction**, not only those that `A` maps to a multiple of themselves, if what was learnt dies out. -/
theorem hope_any (die : Tendsto (fun n => A ^ n) atTop (𝓝 0)) (w x : k → ℝ) {g : ℝ} (hg : g < x ⬝ᵥ w0) : ∃ N, ∀ n ≥ N, g < x ⬝ᵥ (Return.drift A w0)^[n] w := by
  have l : Tendsto (fun n => x ⬝ᵥ (Return.drift A w0)^[n] w) atTop (𝓝 (x ⬝ᵥ (w0 + (0 : Matrix k k ℝ) *ᵥ (w - w0)))) := by
    simp only [Return.idle_claim]
    have c : Continuous fun B : Matrix k k ℝ => x ⬝ᵥ (w0 + B *ᵥ (w - w0)) := by fun_prop
    exact (c.tendsto 0).comp die
  rw [zero_mulVec, add_zero] at l
  exact eventually_atTop.1 (l.eventually (lt_mem_nhds hg))
end Drift
end RecordChecks
end Bamdp

#print axioms Bamdp.RecordChecks.on_average
#print axioms Bamdp.RecordChecks.evens_out
#print axioms Bamdp.RecordChecks.near
#print axioms Bamdp.RecordChecks.where_it_leads
#print axioms Bamdp.RecordChecks.one_reacts
#print axioms Bamdp.RecordChecks.any_order
#print axioms Bamdp.RecordChecks.on_the_way
#print axioms Bamdp.RecordChecks.moves_so
#print axioms Bamdp.RecordChecks.must_shrink
#print axioms Bamdp.RecordChecks.below_nothing
#print axioms Bamdp.RecordChecks.walks_off
#print axioms Bamdp.RecordChecks.hope_any
