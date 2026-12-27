import BamdpShapeConvex

/-!
# Look as far as what is seen is used

`BamdpShapeConvex` says that seeking news is one hill in the shape of the variation. Where its top is hangs on what is known, `S`, which an agent needn't hold. Here is the top in the agent's own terms: how far it departs, and how strongly its later acts read what it saw.

An agent departs by `w s` at turn `s`, at the price `w ⬝ A w / 2`, sees `w s ⬝ θ` with noise of variance `v`, and later reads it with the weight `r j s` for each thing `j` that matters. `whole` is what this agent loses: the prices, what its reading leaves out, and the noise that its reading lets in, `v (r j s)²`.

* `rescaled`: look `c` times as far and read it `1 / c` as strongly. What is made of the hidden stays as it was. The price goes up by `c²`, the noise let in goes down by `c²`, and NOTHING else changes, however good or bad the agent is.
* `balance`: so if no such change helps, the price of each look IS the noise that later acts let in by reading it: `w ⬝ A w / 2 = v ∑ j (r j s)²`.
* `out_of_balance`: if not, for any one look, rescaling saves as nearly as one likes the whole of `(√price - √noise)²`.
* `best_if`: a shape is best of all if no departure, at any turn, costs less than the sum of the squares `(w ⬝ y)²` over all later uses (prices here for `w` in units of the noise; for `w` as above it is `(w ⬝ y)² / v`), and those it makes cost just that. `read_right`: and `(w s ⬝ y) / v` is the weight with which the best reader reads that look.

**Reading.** What a look is worth to a best reader is how strongly the acts after it hang on it. An agent whose acts don't hang on what it saw has nothing to look for: its best look is none (`balance` with `r = 0`). One that lets in more noise than its look cost gains by looking further AND reading less; looking further alone may lose. The balance can be checked on an agent with no measure of what it knows, but it asks how the pay bends in its acts, and how far the noise in what it read moves its later pay. It is no rule to install: it holds wherever the return can't be bettered.

It also tells a poor agent from a good one: news that is read and wasn't paid for, or paid for and not read, is a loss of known size. By hand: a bonus for news shifts the balance, for it pays for looks whether or not an act reads them.

## Limits

* `r` is a weight on things scaled so that a squared error costs 1. For an act whose pay bends by `b` the noise let in costs `b v r² / 2`.
* The old way, no look and nothing read, is in balance too, `0 = 0`, also where it is a bad one. So the balance finds nothing by itself. What tells the old way from the best is `best_if`: whether some departure costs less than its use would be worth.
* `balance` needs that departures show linearly and are read linearly, and that a price is the square of the departure. It is needed for a best way and not enough for one. `best_if` is enough, under all the limits of `BamdpShapeConvex`.
* What an act shows without any departure, and is read as well, isn't in the balance: that has no price.
* `v` is the noise that the AGENT can't account for. In the balance only what it does to the later pay comes in, so it needn't be known apart.
* The like is known for weights of networks with several layers, from memory: following the slope keeps such layers in balance.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LookAsUsed
open ShapeConvex

variable {d ι : Type*} [Fintype d] [DecidableEq d] [Fintype ι] {n T : ℕ}

/-- What an agent loses that departs by `w` and reads by `r`. -/
noncomputable def whole (Λ : Matrix d d ℝ) (A : Fin n → Matrix d d ℝ) (v : ℝ) (x : ι → d → ℝ) (w : Fin n → d → ℝ) (r : ι → Fin n → ℝ) : ℝ :=
  ∑ s, w s ⬝ᵥ A s *ᵥ w s / 2 + ∑ j, (doubt Λ (x j - ∑ s, r j s • w s) + v * ∑ s, r j s ^ 2)

/-- The price of look `s`. -/
noncomputable def price (A : Fin n → Matrix d d ℝ) (w : Fin n → d → ℝ) (s : Fin n) : ℝ := w s ⬝ᵥ A s *ᵥ w s / 2

/-- The noise that is let in by reading it. -/
def let_in (v : ℝ) (r : ι → Fin n → ℝ) (s : Fin n) : ℝ := v * ∑ j, r j s ^ 2

/-- **Further, and read less.** -/
theorem rescaled (Λ : Matrix d d ℝ) (A : Fin n → Matrix d d ℝ) (v : ℝ) (x : ι → d → ℝ) (w : Fin n → d → ℝ) (r : ι → Fin n → ℝ) {c : Fin n → ℝ} (c0 : ∀ s, c s ≠ 0) :
    whole Λ A v x (fun s => c s • w s) (fun j s => (c s)⁻¹ * r j s) = ∑ s, (c s ^ 2 * price A w s + (c s ^ 2)⁻¹ * let_in v r s) + ∑ j, doubt Λ (x j - ∑ s, r j s • w s) := by
  have e1 : ∀ j, ∑ s, ((c s)⁻¹ * r j s) • c s • w s = ∑ s, r j s • w s := fun j => sum_congr rfl fun s _ => by
    rw [smul_smul]; congr 1; have := c0 s; field_simp
  have e2 : ∀ s, c s • w s ⬝ᵥ A s *ᵥ (c s • w s) / 2 = c s ^ 2 * price A w s := fun s => by
    unfold price; rw [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]; ring
  have e3 : ∑ j, v * ∑ s, ((c s)⁻¹ * r j s) ^ 2 = ∑ s, (c s ^ 2)⁻¹ * let_in v r s := by
    simp only [let_in, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun s _ => sum_congr rfl fun j _ => by rw [mul_pow, inv_pow]; ring
  unfold whole
  simp only [e1, e2, sum_add_distrib, e3]
  ring

lemma as_is (Λ : Matrix d d ℝ) (A : Fin n → Matrix d d ℝ) (v : ℝ) (x : ι → d → ℝ) (w : Fin n → d → ℝ) (r : ι → Fin n → ℝ) :
    whole Λ A v x w r = ∑ s, (price A w s + let_in v r s) + ∑ j, doubt Λ (x j - ∑ s, r j s • w s) := by
  have h := rescaled Λ A v x w r (c := fun _ => 1) fun _ => one_ne_zero
  simpa using h

/-- Look `s` alone gone `c` times as far. -/
noncomputable def further (w : Fin n → d → ℝ) (s : Fin n) (c : ℝ) : Fin n → d → ℝ := fun t => (if t = s then c else 1) • w t

/-- Look `s` alone read `1 / c` as strongly. -/
noncomputable def less (r : ι → Fin n → ℝ) (s : Fin n) (c : ℝ) : ι → Fin n → ℝ := fun j t => (if t = s then c else 1)⁻¹ * r j t

/-- Rescaling the look `s` alone, by `c² = q`. -/
lemma alone (Λ : Matrix d d ℝ) (A : Fin n → Matrix d d ℝ) (v : ℝ) (x : ι → d → ℝ) (w : Fin n → d → ℝ) (r : ι → Fin n → ℝ) (s : Fin n) {q : ℝ} (q0 : 0 < q) :
    whole Λ A v x (further w s √q) (less r s √q) = whole Λ A v x w r - (price A w s + let_in v r s) + (q * price A w s + q⁻¹ * let_in v r s) := by
  let c : Fin n → ℝ := fun t => if t = s then √q else 1
  have c0 : ∀ t, c t ≠ 0 := fun t => by
    simp only [c]; split_ifs
    · exact (Real.sqrt_pos.2 q0).ne'
    · exact one_ne_zero
  refine (rescaled Λ A v x w r c0).trans ?_
  rw [as_is Λ A v x w r, ← add_sum_erase univ _ (mem_univ s), ← add_sum_erase univ (fun s => price A w s + let_in v r s) (mem_univ s)]
  have rest : ∑ t ∈ univ.erase s, (c t ^ 2 * price A w t + (c t ^ 2)⁻¹ * let_in v r t) = ∑ t ∈ univ.erase s, (price A w t + let_in v r t) := sum_congr rfl fun t ht => by
    simp [c, ne_of_mem_erase ht]
  rw [rest]
  simp only [c, ite_true, Real.sq_sqrt q0.le]
  ring

variable {A : Fin n → Matrix d d ℝ} (hA : ∀ s, (A s).PosSemidef)
include hA

lemma price_pos (w : Fin n → d → ℝ) (s : Fin n) : 0 ≤ price A w s := div_nonneg (by simpa using (hA s).dotProduct_mulVec_nonneg (w s)) two_pos.le

/-- **Out of balance is a loss of known size**, or as near to it as one likes. -/
theorem out_of_balance (Λ : Matrix d d ℝ) {v : ℝ} (v0 : 0 ≤ v) (x : ι → d → ℝ) (w : Fin n → d → ℝ) (r : ι → Fin n → ℝ) (s : Fin n) {e : ℝ} (e0 : 0 < e) :
    ∃ c : ℝ, 0 < c ∧ whole Λ A v x (further w s c) (less r s c) ≤ whole Λ A v x w r - (√(price A w s) - √(let_in v r s)) ^ 2 + e := by
  have X0 := price_pos hA w s
  have Y0 : 0 ≤ let_in v r s := mul_nonneg v0 (sum_nonneg fun j _ => sq_nonneg _)
  set X := price A w s with hX
  set Y := let_in v r s with hY
  -- a little added to both, so that neither is nought
  obtain ⟨g, g0, hg⟩ : ∃ g : ℝ, 0 < g ∧ 2 * √((X + g) * (Y + g)) ≤ 2 * √(X * Y) + e := by
    have cont : Continuous fun g : ℝ => 2 * √((X + g) * (Y + g)) := by fun_prop
    have h := (cont.tendsto 0).eventually_lt_const (show 2 * √((X + 0) * (Y + 0)) < 2 * √(X * Y) + e by simp [e0])
    obtain ⟨g, hg, g0⟩ := ((h.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin : Set.Ioi (0 : ℝ) ∈ nhdsWithin 0 (Set.Ioi 0))).exists
    exact ⟨g, g0, hg.le⟩
  have a0 : 0 < X + g := by linarith
  have b0 : 0 < Y + g := by linarith
  have q0 : 0 < √((Y + g) / (X + g)) := Real.sqrt_pos.2 (div_pos b0 a0)
  have h := alone Λ A v x w r s q0
  refine ⟨_, Real.sqrt_pos.2 q0, ?_⟩
  rw [h, ← hX, ← hY]
  have key : √((Y + g) / (X + g)) * (X + g) + (√((Y + g) / (X + g)))⁻¹ * (Y + g) = 2 * √((X + g) * (Y + g)) := by
    have pq : ∀ P Q : ℝ, 0 < P → 0 < Q → Q / P * P ^ 2 + (Q / P)⁻¹ * Q ^ 2 = 2 * (P * Q) := fun P Q hP hQ => by field_simp; ring
    have := pq _ _ (Real.sqrt_pos.2 a0) (Real.sqrt_pos.2 b0)
    rwa [Real.sq_sqrt a0.le, Real.sq_sqrt b0.le, ← Real.sqrt_div b0.le, ← Real.sqrt_mul a0.le] at this
  have le1 : √((Y + g) / (X + g)) * X ≤ √((Y + g) / (X + g)) * (X + g) := mul_le_mul_of_nonneg_left (by linarith) q0.le
  have le2 : (√((Y + g) / (X + g)))⁻¹ * Y ≤ (√((Y + g) / (X + g)))⁻¹ * (Y + g) := mul_le_mul_of_nonneg_left (by linarith) (inv_pos.2 q0).le
  have sq : (√X - √Y) ^ 2 = X + Y - 2 * √(X * Y) := by
    rw [Real.sqrt_mul X0, sub_sq, Real.sq_sqrt X0, Real.sq_sqrt Y0]; ring
  rw [sq]
  linarith

/-- **The price of a look is the noise that is let in by reading it**, if nothing is to be won by looking further and reading less, or the other way. -/
theorem balance (Λ : Matrix d d ℝ) {v : ℝ} (v0 : 0 ≤ v) (x : ι → d → ℝ) (w : Fin n → d → ℝ) (r : ι → Fin n → ℝ) (s : Fin n) (best : ∀ c : ℝ, 0 < c → whole Λ A v x w r ≤ whole Λ A v x (further w s c) (less r s c)) :
    price A w s = let_in v r s := by
  have X0 := price_pos hA w s
  have Y0 : 0 ≤ let_in v r s := mul_nonneg v0 (sum_nonneg fun j _ => sq_nonneg _)
  have h : (√(price A w s) - √(let_in v r s)) ^ 2 ≤ 0 := le_of_forall_pos_le_add fun e e0 => by
    obtain ⟨c, c0, h⟩ := out_of_balance hA Λ v0 x w r s e0
    linarith [best c c0]
  have h0 : √(price A w s) = √(let_in v r s) := by
    have := pow_eq_zero_iff two_ne_zero |>.1 (le_antisymm h (sq_nonneg _))
    linarith
  rw [← Real.sq_sqrt X0, h0, Real.sq_sqrt Y0]

omit hA

/-- The best reader of given looks: `least` is met by the weights `(w s ⬝ y) / v`. -/
theorem read_right {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) (w : Fin n → d → ℝ) {v : ℝ} (hv : 0 < v) (hS : (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s)).PosDef) (x : d → ℝ) :
    let y := (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s))⁻¹ *ᵥ x
    doubt Λ (x - ∑ s, (v⁻¹ * (w s ⬝ᵥ y)) • w s) + v * ∑ s, (v⁻¹ * (w s ⬝ᵥ y)) ^ 2 = doubt (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s)) x := by
  intro y
  have hb : Λ *ᵥ y + ∑ s, (v⁻¹ * (w s ⬝ᵥ y)) • w s = x := by
    have h := back hS x
    rw [add_mulVec, sum_mulVec] at h
    refine Eq.trans ?_ h
    congr 1
    refine sum_congr rfl fun s _ => ?_
    rw [smul_mulVec, vecMulVec_mulVec]
    ext i; simp [y, mul_comm, mul_left_comm]
  have hx : x - ∑ s, (v⁻¹ * (w s ⬝ᵥ y)) • w s = Λ *ᵥ y := by rw [← hb]; simp
  have hi : Λ⁻¹ *ᵥ (Λ *ᵥ y) = y := by
    rw [mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 hΛ.isUnit), one_mulVec]
  have e1 : doubt Λ (Λ *ᵥ y) = y ⬝ᵥ Λ *ᵥ y := by unfold doubt; rw [hi, dotProduct_comm]
  have e2 : doubt (Λ + ∑ s, v⁻¹ • vecMulVec (w s) (w s)) x = y ⬝ᵥ x := by unfold doubt; exact dotProduct_comm _ _
  rw [hx, e1, e2]
  conv_rhs => rw [← hb]
  rw [dotProduct_add, dotProduct_sum, mul_sum]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  rw [dotProduct_smul, smul_eq_mul, dotProduct_comm y (w s)]
  field_simp

/-- **Enough for a best shape of all.** `y t i` is what use `i` at turn `t` hangs on; no departure is cheaper than what later uses make of it, and those made cost just that. -/
theorem best_if {Λ : Matrix d d ℝ} (hΛ : Λ.PosDef) {A : Fin T → Matrix d d ℝ} {x : Fin T → ι → d → ℝ} {U : Fin T → Matrix d d ℝ} (hU : ∀ t, (U t).PosSemidef)
    {y : Fin T → ι → d → ℝ} (hy : ∀ t i, y t i = (known Λ U t)⁻¹ *ᵥ x t i)
    (dear : ∀ s, ∀ M : Matrix d d ℝ, M.PosSemidef → ∑ t with s < t, ∑ i, y t i ⬝ᵥ M *ᵥ y t i ≤ (A s * M).trace / 2)
    (just : ∀ s, ∑ t with s < t, ∑ i, y t i ⬝ᵥ U s *ᵥ y t i = (A s * U s).trace / 2)
    {U' : Fin T → Matrix d d ℝ} (hU' : ∀ t, (U' t).PosSemidef) : loss Λ A x U ≤ loss Λ A x U' := by
  have form : ∀ (V : Fin T → Matrix d d ℝ) t i, y t i ⬝ᵥ known Λ V t *ᵥ y t i = y t i ⬝ᵥ Λ *ᵥ y t i + ∑ s with s < t, y t i ⬝ᵥ V s *ᵥ y t i := fun V t i => by
    rw [known, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
  have swap : ∀ V : Fin T → Matrix d d ℝ, ∑ t, ∑ i, ∑ s with s < t, y t i ⬝ᵥ V s *ᵥ y t i = ∑ s, ∑ t with s < t, ∑ i, y t i ⬝ᵥ V s *ᵥ y t i := fun V => by
    simp only [sum_filter]
    rw [sum_congr rfl fun t _ => sum_comm, sum_comm]
    exact sum_congr rfl fun s _ => sum_congr rfl fun t _ => by split_ifs <;> simp
  let B : ℝ := ∑ t, ∑ i, (2 * (x t i ⬝ᵥ y t i) - y t i ⬝ᵥ Λ *ᵥ y t i)
  have split : ∀ V : Fin T → Matrix d d ℝ, ∑ t, ∑ i, ((2 * (x t i ⬝ᵥ y t i) - y t i ⬝ᵥ Λ *ᵥ y t i) - ∑ s with s < t, y t i ⬝ᵥ V s *ᵥ y t i) = B - ∑ t, ∑ i, ∑ s with s < t, y t i ⬝ᵥ V s *ᵥ y t i := fun V => by
    rw [← sum_sub_distrib]; exact sum_congr rfl fun t _ => sum_sub_distrib _ _
  have here : loss Λ A x U = B := by
    have e : ∀ t i, doubt (known Λ U t) (x t i) = (2 * (x t i ⬝ᵥ y t i) - y t i ⬝ᵥ Λ *ᵥ y t i) - ∑ s with s < t, y t i ⬝ᵥ U s *ᵥ y t i := fun t i => by
      rw [← reached (known_pos hΛ hU t), ← hy, form]; ring
    unfold loss
    rw [sum_add_distrib, sum_congr rfl fun t _ => sum_congr rfl fun i _ => e t i, split U, swap, sum_congr rfl fun s _ => just s]
    ring
  have there : B ≤ loss Λ A x U' := by
    have e : ∀ t i, (2 * (x t i ⬝ᵥ y t i) - y t i ⬝ᵥ Λ *ᵥ y t i) - ∑ s with s < t, y t i ⬝ᵥ U' s *ᵥ y t i ≤ doubt (known Λ U' t) (x t i) := fun t i => by
      have := below (known_pos hΛ hU' t) (x t i) (y t i)
      rw [form] at this; linarith
    have h1 := sum_le_sum fun t (_ : t ∈ (univ : Finset (Fin T))) => sum_le_sum fun i (_ : i ∈ (univ : Finset ι)) => e t i
    have h2 := sum_le_sum fun s (_ : s ∈ (univ : Finset (Fin T))) => dear s (U' s) (hU' s)
    rw [split U', swap] at h1
    unfold loss
    rw [sum_add_distrib]
    linarith
  exact here.le.trans there

end LookAsUsed
end Bamdp
#print axioms Bamdp.LookAsUsed.rescaled
#print axioms Bamdp.LookAsUsed.balance
#print axioms Bamdp.LookAsUsed.out_of_balance
#print axioms Bamdp.LookAsUsed.read_right
#print axioms Bamdp.LookAsUsed.best_if
