import BamdpStack
import BamdpReread


/-!
# What the keys could be trained by: the cost of telling all pay that came

`way = Σ (e² / s + log s)`: each error met on the way by the size it was foretold to have, and the log of that size.

**It is a sound cost of telling pay, for links read with given acts.**
* `whole`: the order of the links doesn't matter.
* `price`, `worth_it`: a new number in the key is passed through the state as if it were pay. `A` is what the state can't foretell of it, `b` how far that goes along with the errors met. It costs `log (1 + q A)` and brings `q b² / (1 + q A)`. Some doubt `q` makes it worth it exactly if `b² > A`.
* `by_heart`, first half: keys that show nothing get only the value of knowing nothing. The target is pay, so there is nothing to win by making it small.

**What it doesn't do.**
* `copy`: it doesn't take away the reward of a copied key. A copy is a larger start doubt, and is worth it where the start doubt was too small.
* `by_heart`, second half: it doesn't price the search for the key. One number made after the life brings any pays down to a constant and a log.
* `all_at_once`: foretelling with all keys in the running, each weighed by how it did so far, does price it, at `2 log (1/π)`.
* `jump`: with links read by today's best act it isn't continuous. Where two acts change places it jumps, though their claims are equal there.

**It isn't the loss of acts.**
* `wrong_order`: a key that says nothing of acts can be cheaper, by as much as one likes, than one that sorts them rightly.
* `at_a_place`: the loss at a place is bounded by what the state is wrong by along the *difference of two acts' keys*. `way` holds no such difference.
* `met_part`: its first half bounds the part of the loss that is met on the way, the state's own over-claims.

What it does not say.
* That some cost of the record alone bounds the loss. Two keys that agree on all lived links have the same `way`, whatever they say of acts never lived.
* `at_a_place` holds for any weights `θ`, but says something of the true loss only if `θ` sorts the acts as they are.
* Not new: `way` is, but for a constant, -2 log of the evidence of a Gaussian linear model (MacKay), over links as in Gaussian-process TD (Engel, Mannor, Meir). `worth_it` is the rule of the fast relevance vector machine (Tipping, Faul). That evidence overfits when keys are learnt by it: Ober, Rasmussen, van der Wilk. `all_at_once` is the usual bound for mixtures. Named from memory.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace KeyPrice
open Finset LifeList Matrix Stack

section Way
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {S0 : k → ℝ} {φ : ℕ → k → ℝ} {y : ℕ → ℝ}

/-- What the state foretells the size of its error to be at time `t`. -/
noncomputable def size (v : ℝ) (P0 : Matrix k k ℝ) (φ : ℕ → k → ℝ) (t : ℕ) : ℝ := Belief.spread v (cov v P0 φ t) (φ t)

/-- What the pays cost to tell, one after the other, by keys `φ`: each error by its foretold size, and the log of that size. -/
noncomputable def way (v : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (N : ℕ) : ℝ := errors v P0 S0 φ y N + ∑ t ∈ range N, Real.log (size v P0 φ t)

lemma size_pos (hv : 0 < v) (hP : P0.PosDef) (t : ℕ) : 0 < size v P0 φ t := Belief.spread_pos hv (cov_pos hv hP t)

/-- **The whole of it doesn't depend on the order of what was lived**: for any weights `u`, what they are from the start and leave wrong, and how much the doubt has shrunk, less how far `u` is from the weights at the end. -/
theorem whole (hv : 0 < v) (hP : P0.PosDef) (u : k → ℝ) (N : ℕ) : way v P0 S0 φ y N = Belief.energy P0 S0 u + v⁻¹ * ∑ t ∈ range N, (y t - φ t ⬝ᵥ u) ^ 2 - Belief.energy (cov v P0 φ N) (center v P0 S0 φ y N) u + N * Real.log v + (Real.log P0.det - Real.log (cov v P0 φ N).det) := by
  have h1 := errors_eq (S0 := S0) (φ := φ) (y := y) hv hP u N
  have h2 : ∑ t ∈ range N, Real.log (size v P0 φ t) = N * Real.log v + (Real.log P0.det - Real.log (cov v P0 φ N).det) := by
    induction N with
    | zero => simp [cov]
    | succ N ih =>
      have h3 := logdet_down (φ := φ) hv hP N
      have h4 : Real.log (size v P0 φ N) = Real.log v + Real.log (1 + φ N ⬝ᵥ cov v P0 φ N *ᵥ φ N / v) := by
        have h5 := size_pos (φ := φ) hv hP N
        have e : size v P0 φ N = v * (1 + φ N ⬝ᵥ cov v P0 φ N *ᵥ φ N / v) := by rw [size, Belief.spread]; field_simp
        rw [e] at h5 ⊢
        exact Real.log_mul hv.ne' (pos_of_mul_pos_right h5 hv.le).ne'
      rw [sum_range_succ, ih (errors_eq hv hP u N), h4]; push_cast; linarith
  rw [way, h2]; linarith
end Way

/-! ### What one more key costs and brings -/

section One
variable {k : Type*} [Fintype k] [DecidableEq k] {v q : ℝ} {P0 : Matrix k k ℝ} {S0 : k → ℝ} {φ : ℕ → k → ℝ} {y ψ : ℕ → ℝ}

/-- What the state can't foretell of `ψ`, the new number in the key, from the keys it has: `ψ` is passed through it as if it were pay. -/
noncomputable def fresh' (v : ℝ) (P0 : Matrix k k ℝ) (φ : ℕ → k → ℝ) (ψ : ℕ → ℝ) (t : ℕ) : ℝ := ψ t - φ t ⬝ᵥ center v P0 0 φ ψ t

/-- How much there is of that, by the sizes of the errors. -/
noncomputable def news (v : ℝ) (P0 : Matrix k k ℝ) (φ : ℕ → k → ℝ) (ψ : ℕ → ℝ) (N : ℕ) : ℝ := errors v P0 0 φ ψ N

/-- How far it goes along with the errors met. -/
noncomputable def along (v : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (φ : ℕ → k → ℝ) (y ψ : ℕ → ℝ) (N : ℕ) : ℝ := ∑ t ∈ range N, (size v P0 φ t)⁻¹ * (fresh' v P0 φ ψ t * (y t - φ t ⬝ᵥ center v P0 S0 φ y t))

/-- The state whose key also shows `ψ`, with first weight 0 and doubt `q`. -/
noncomputable abbrev more (φ : ℕ → k → ℝ) (ψ : ℕ → ℝ) (t : ℕ) : k ⊕ Unit → ℝ := Sum.elim (φ t) fun _ => ψ t

lemma center_lin (a : ℝ) (t : ℕ) : center v P0 S0 φ (fun t => y t - a * ψ t) t = center v P0 S0 φ y t - a • center v P0 0 φ ψ t := by
  induction t with
  | zero => simp [center]
  | succ t ih => rw [center, center, center, ih, dotProduct_sub, dotProduct_smul]; ext i; simp; ring

lemma errors_lin (a : ℝ) (N : ℕ) : errors v P0 S0 φ (fun t => y t - a * ψ t) N = errors v P0 S0 φ y N - 2 * a * along v P0 S0 φ y ψ N + a ^ 2 * news v P0 φ ψ N := by
  rw [news, errors, errors, errors, along, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun t _ => ?_
  rw [center_lin, dotProduct_sub, dotProduct_smul, size, fresh', smul_eq_mul]; ring

lemma news_nonneg (hv : 0 < v) (hP : P0.PosDef) (N : ℕ) : 0 ≤ news v P0 φ ψ N := by
  rw [news, errors]
  exact sum_nonneg fun t _ => mul_nonneg (inv_nonneg.2 (size_pos (φ := φ) hv hP t).le) (sq_nonneg _)

lemma one_pos' {q : ℝ} (hq : 0 < q) : (q • (1 : Matrix Unit Unit ℝ)).PosDef := PosDef.one.smul hq

lemma one_energy {q : ℝ} (hq : 0 < q) (a : Unit → ℝ) : Belief.energy (q • 1) 0 a = a () ^ 2 / q := by
  have : (q • (1 : Matrix Unit Unit ℝ))⁻¹ = q⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ hq.ne']; simp)
  rw [Belief.energy, this]; simp [smul_mulVec, dotProduct]; field_simp

lemma errors_more (hv : 0 < v) (hP : P0.PosDef) (hq : 0 < q) (N : ℕ) :
    errors v (fromBlocks P0 0 0 (q • 1)) (Sum.elim S0 0) (more φ ψ) y N = errors v P0 S0 φ y N - q * along v P0 S0 φ y ψ N ^ 2 / (1 + q * news v P0 φ ψ N) := by
  set A := news v P0 φ ψ N
  set b := along v P0 S0 φ y ψ N
  have hA : 0 ≤ A := news_nonneg hv hP N
  have h0 : 0 < 1 + q * A := by positivity
  obtain ⟨⟨x, hx⟩, low⟩ := (pressure (S0 := S0) (φ := φ) (ψ := fun t (_ : Unit) => ψ t) (y := y) hv hP (one_pos' hq) N).1
  have un : ∀ (t : ℕ) (a : Unit → ℝ), (fun _ : Unit => ψ t) ⬝ᵥ a = a () * ψ t := fun t a => by simp [dotProduct, mul_comm]
  refine le_antisymm ?_ ?_
  · set a := q * b / (1 + q * A)
    refine (low ⟨(center v P0 S0 φ (fun t => y t - a * ψ t) N, fun _ => a), rfl⟩).trans (le_of_eq ?_)
    have h1 := errors_eq (S0 := S0) (φ := φ) (y := fun t => y t - a * ψ t) hv hP (center v P0 S0 φ (fun t => y t - a * ψ t) N) N
    rw [show Belief.energy (cov v P0 φ N) (center v P0 S0 φ (fun t => y t - a * ψ t) N) (center v P0 S0 φ (fun t => y t - a * ψ t) N) = 0 by simp [Belief.energy], add_zero, errors_lin] at h1
    have h2 : ∑ t ∈ range N, (y t - (φ t ⬝ᵥ center v P0 S0 φ (fun t => y t - a * ψ t) N + (fun _ : Unit => ψ t) ⬝ᵥ fun _ => a)) ^ 2 = ∑ t ∈ range N, (y t - a * ψ t - φ t ⬝ᵥ center v P0 S0 φ (fun t => y t - a * ψ t) N) ^ 2 := sum_congr rfl fun t _ => by rw [un]; ring
    beta_reduce
    dsimp only
    rw [h2, one_energy hq]
    have h3 : a ^ 2 / q - 2 * a * b + a ^ 2 * A = - (q * b ^ 2 / (1 + q * A)) := by simp only [a]; field_simp; ring
    linarith
  · rw [show errors v (fromBlocks P0 0 0 (q • 1)) (Sum.elim S0 0) (more φ ψ) y N = _ from hx.symm]
    beta_reduce
    rw [one_energy hq]
    set a := x.2 ()
    have h1 := (errors_least (S0 := S0) (φ := φ) (y := fun t => y t - a * ψ t) hv hP N).2 ⟨x.1, rfl⟩
    beta_reduce at h1
    rw [errors_lin] at h1
    have h2 : ∑ t ∈ range N, (y t - (φ t ⬝ᵥ x.1 + (fun _ : Unit => ψ t) ⬝ᵥ x.2)) ^ 2 = ∑ t ∈ range N, (y t - a * ψ t - φ t ⬝ᵥ x.1) ^ 2 := sum_congr rfl fun t _ => by rw [un]; ring
    rw [h2]
    have h3 : a ^ 2 / q - 2 * a * b + a ^ 2 * A + q * b ^ 2 / (1 + q * A) = ((1 + q * A) * a - q * b) ^ 2 / (q * (1 + q * A)) := by field_simp; ring
    have h4 : 0 ≤ ((1 + q * A) * a - q * b) ^ 2 / (q * (1 + q * A)) := by positivity
    linarith

lemma still {k : Type*} [Fintype k] [DecidableEq k] {P0 : Matrix k k ℝ} {φ : ℕ → k → ℝ} (N : ℕ) : ∀ t ≤ N, center v P0 0 φ (fun t => if t = N then 1 else 0) t = 0 := fun t => by
  induction t with
  | zero => intro _; rfl
  | succ t ih => intro h; rw [center, ih (by omega)]; simp [show t ≠ N by omega]

lemma last_one {k : Type*} [Fintype k] [DecidableEq k] {P0 : Matrix k k ℝ} {φ : ℕ → k → ℝ} (N : ℕ) : errors v P0 0 φ (fun t => if t = N then 1 else 0) (N + 1) = (size v P0 φ N)⁻¹ := by
  rw [errors, sum_range_succ, sum_eq_zero fun t ht => ?_, still N N le_rfl]
  · simp [size]
  · have := mem_range.1 ht
    rw [still N t (by omega)]; simp [show t ≠ N by omega]

lemma size_more (hv : 0 < v) (hP : P0.PosDef) (hq : 0 < q) (N : ℕ) : size v (fromBlocks P0 0 0 (q • 1)) (more φ ψ) N * (1 + q * news v P0 φ ψ N) = size v P0 φ N * (1 + q * news v P0 φ ψ (N + 1)) := by
  have h1 := errors_more (S0 := 0) (φ := φ) (ψ := ψ) (y := fun t => if t = N then 1 else 0) hv hP hq (N + 1)
  have e0 : (Sum.elim 0 0 : k ⊕ Unit → ℝ) = 0 := by ext (i | i) <;> rfl
  rw [e0, last_one, last_one] at h1
  have h2 : along v P0 0 φ (fun t => if t = N then 1 else 0) ψ (N + 1) = (size v P0 φ N)⁻¹ * fresh' v P0 φ ψ N := by
    rw [along, sum_range_succ, sum_eq_zero fun t ht => ?_, still N N le_rfl]
    · simp
    · have := mem_range.1 ht
      rw [still N t (by omega)]; simp [show t ≠ N by omega]
  have h3 : news v P0 φ ψ (N + 1) = news v P0 φ ψ N + (size v P0 φ N)⁻¹ * fresh' v P0 φ ψ N ^ 2 := by rw [news, news, errors, errors, sum_range_succ]; rfl
  have s0 := size_pos (φ := φ) hv hP N
  have s1 := size_pos (φ := more φ ψ) hv (both_pos hP (one_pos' hq)) N
  have a0 := news_nonneg (φ := φ) (ψ := ψ) hv hP N
  have a1 := news_nonneg (φ := φ) (ψ := ψ) hv hP (N + 1)
  set s := size v P0 φ N
  set s' := size v (fromBlocks P0 0 0 (q • 1)) (more φ ψ) N
  set A := news v P0 φ ψ N
  set A' := news v P0 φ ψ (N + 1)
  set f := fresh' v P0 φ ψ N
  have p1 : 0 < 1 + q * A' := by positivity
  have h4 : s'⁻¹ = (1 + q * A) / (s * (1 + q * A')) := by
    rw [h1, h2, eq_div_iff (by positivity)]
    have : (s⁻¹ - q * (s⁻¹ * f) ^ 2 / (1 + q * A')) * (s * (1 + q * A')) = (1 + q * A') - q * (s⁻¹ * f ^ 2) := by field_simp
    rw [this, h3]; ring
  rw [inv_eq_iff_eq_inv, inv_div] at h4
  have p0 : 0 < 1 + q * A := by positivity
  rw [h4]; field_simp

/-- **What one more number in the key costs and brings.** The log of the sizes grows by `log (1 + q A)`, with `A` all that is new in it by the sizes foretold; the errors fall by `q b² / (1 + q A)`, with `b` how far the new goes along with the errors met. -/
theorem price (hv : 0 < v) (hP : P0.PosDef) (hq : 0 < q) (N : ℕ) :
    way v (fromBlocks P0 0 0 (q • 1)) (Sum.elim S0 0) (more φ ψ) y N = way v P0 S0 φ y N + Real.log (1 + q * news v P0 φ ψ N) - q * along v P0 S0 φ y ψ N ^ 2 / (1 + q * news v P0 φ ψ N) := by
  have h : ∑ t ∈ range N, Real.log (size v (fromBlocks P0 0 0 (q • 1)) (more φ ψ) t) = ∑ t ∈ range N, Real.log (size v P0 φ t) + Real.log (1 + q * news v P0 φ ψ N) := by
    induction N with
    | zero => simp [news, errors]
    | succ N ih =>
      have h1 := size_more (φ := φ) (ψ := ψ) hv hP hq N
      have a0 := news_nonneg (φ := φ) (ψ := ψ) hv hP N
      have a1 := news_nonneg (φ := φ) (ψ := ψ) hv hP (N + 1)
      have h2 := congrArg Real.log h1
      rw [Real.log_mul (size_pos hv (both_pos hP (one_pos' hq)) N).ne' (by positivity), Real.log_mul (size_pos hv hP N).ne' (by positivity)] at h2
      rw [sum_range_succ, sum_range_succ, ih]; linarith
  rw [way, way, h, errors_more hv hP hq]; ring

/-- **When it is worth its price**: for some doubt `q` exactly if `A < b²`; with the best `q` it brings `b²/A - 1 - log (b²/A)`. If `b² ≤ A`, no doubt makes it cheaper. -/
theorem worth_it (hv : 0 < v) (hP : P0.PosDef) (N : ℕ) :
    let A := news v P0 φ ψ N
    let b := along v P0 S0 φ y ψ N
    let more' := fun q : ℝ => way v (fromBlocks P0 0 0 (q • 1)) (Sum.elim S0 0) (more φ ψ) y N
    (b ^ 2 ≤ A → ∀ q > 0, way v P0 S0 φ y N ≤ more' q) ∧
      (0 < A → A < b ^ 2 → 0 < (b ^ 2 - A) / A ^ 2 ∧ more' ((b ^ 2 - A) / A ^ 2) = way v P0 S0 φ y N - (b ^ 2 / A - 1 - Real.log (b ^ 2 / A)) ∧ 0 < b ^ 2 / A - 1 - Real.log (b ^ 2 / A)) := by
  intro A b more'
  have hA : 0 ≤ A := news_nonneg hv hP N
  refine ⟨fun h q hq => ?_, fun h0 h => ?_⟩
  · have p := price (S0 := S0) (φ := φ) (ψ := ψ) (y := y) hv hP hq N
    have p0 : 0 < 1 + q * A := by positivity
    have h1 := Real.one_sub_inv_le_log_of_pos p0
    have h2 : q * b ^ 2 / (1 + q * A) ≤ 1 - (1 + q * A)⁻¹ := by
      rw [div_le_iff₀ p0, sub_mul, inv_mul_cancel₀ p0.ne']; nlinarith
    simp only [more']; rw [p]; linarith
  · have q0 : 0 < (b ^ 2 - A) / A ^ 2 := div_pos (by linarith) (by positivity)
    have z : 1 < b ^ 2 / A := by rwa [one_lt_div h0]
    refine ⟨q0, ?_, by linarith [Real.log_lt_sub_one_of_pos (by linarith) z.ne']⟩
    simp only [more']
    rw [price hv hP q0]
    have e : 1 + (b ^ 2 - A) / A ^ 2 * news v P0 φ ψ N = b ^ 2 / A := by change 1 + (b ^ 2 - A) / A ^ 2 * A = _; field_simp; ring
    have b0 : b ≠ 0 := fun hb => by rw [hb] at h; norm_num at h; linarith
    rw [e]
    have : (b ^ 2 - A) / A ^ 2 * along v P0 S0 φ y ψ N ^ 2 / (b ^ 2 / A) = b ^ 2 / A - 1 := by change (b ^ 2 - A) / A ^ 2 * b ^ 2 / (b ^ 2 / A) = _; field_simp
    rw [this]; ring

/-- **What it doesn't price is the search for the key.** Keys that show nothing pay `y²/v` for each act lived. One number, made after the life so that along it the key falls by the pay that came, brings that down to `1/q` and a log, whatever the pays were. -/
theorem by_heart (hv : 0 < v) (hP : P0.PosDef) (hq : 0 < q) (N : ℕ) :
    let S := v⁻¹ * ∑ t ∈ range N, y t ^ 2
    way v P0 0 (fun _ => 0) y N = S + N * Real.log v ∧ way v (fromBlocks P0 0 0 (q • 1)) (Sum.elim 0 0) (more (fun _ => 0) y) y N ≤ 1 / q + Real.log (1 + q * S) + N * Real.log v := by
  intro S
  have c0 : ∀ (y : ℕ → ℝ) t, center v P0 0 (fun _ => 0) y t = 0 := fun y t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [center, ih]; simp [Belief.gain]
  have s : ∀ t, size v P0 (fun _ => 0) t = v := fun t => by simp [size, Belief.spread]
  have e : errors v P0 0 (fun _ => 0) y N = S := by simp only [errors, S, mul_sum]; exact sum_congr rfl fun t _ => by rw [show Belief.spread v (cov v P0 (fun _ => 0) t) 0 = v from s t]; simp
  have h1 : way v P0 0 (fun _ => 0) y N = S + N * Real.log v := by rw [way, e]; simp [s]
  have h2 : along v P0 0 (fun _ => 0) y y N = S := by simp only [along, S, mul_sum, s, fresh']; exact sum_congr rfl fun t _ => by simp only [c0, dotProduct_zero, sub_zero]; ring
  have h3 : news v P0 (fun _ => 0) y N = S := e
  refine ⟨h1, ?_⟩
  have hS : 0 ≤ S := by positivity
  rw [price hv hP hq, h1, h2, h3]
  have : S - q * S ^ 2 / (1 + q * S) ≤ 1 / q := by
    have p0 : 0 < 1 + q * S := by positivity
    rw [show S - q * S ^ 2 / (1 + q * S) = S / (1 + q * S) by field_simp; ring, div_le_div_iff₀ p0 hq]; nlinarith
  linarith
end One

/-- **A copy of a key is a larger start doubt, no more and no less**, so the log doesn't take its reward away. Key 1, pays `a` and `b`: showing the key twice changes the whole by `log (5/3) - (a+b)²/15`. For pays 1, 0 it costs; for 2, 2 it brings. -/
theorem copy (a b : ℝ) : way 1 (1 : Matrix (Fin 2) (Fin 2) ℝ) 0 (fun _ _ => 1) (fun t => if t = 0 then a else b) 2 - way 1 (1 : Matrix (Fin 1) (Fin 1) ℝ) 0 (fun _ _ => 1) (fun t => if t = 0 then a else b) 2 = Real.log (5 / 3) - (a + b) ^ 2 / 15 := by
  have l5 : Real.log (5 / 3) = Real.log 3 + Real.log (5 / 3) - (Real.log 2 + Real.log (3 / 2)) := by
    rw [← Real.log_mul (by norm_num) (by norm_num), ← Real.log_mul (by norm_num) (by norm_num), ← Real.log_div (by norm_num) (by norm_num)]; norm_num
  rw [l5]
  simp only [way, errors, size, sum_range_succ, sum_range_zero, center, cov, Pace.step_sub]
  simp [Belief.gain, Belief.spread, dotProduct, mulVec, vecMulVec_apply, Fin.sum_univ_two, Matrix.one_apply]
  norm_num; ring

/-- **Read with the act that is best now, it jumps.** One link pays `r` and ends where one act has key 0 and one has key 1. The weight is near 0, so the two claim nearly the same. By its sign the link is read as `0` or as `-1`; the cost is `r²` on one side and nears `r²/2 + log 2` on the other. -/
theorem jump (r w : ℝ) : way 1 (1 : Matrix Unit Unit ℝ) (fun _ => w) (fun _ _ => 0) (fun _ => r) 1 = r ^ 2 ∧ way 1 (1 : Matrix Unit Unit ℝ) (fun _ => w) (fun _ _ => -1) (fun _ => r) 1 = (r + w) ^ 2 / 2 + Real.log 2 := by
  constructor <;> simp [way, errors, size, center, cov, Belief.spread, dotProduct, mulVec] <;> norm_num <;> ring

/-- **What its first half does bound**: the errors met on the way, taken together. On a life where each link is read as it was when it was lived, less their sum is the second part of `Reread.three`: what the state's own acts brought less than claimed. The first part, claims too low along the better life, isn't in it. -/
theorem met_part {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {S0 : k → ℝ} {φ : ℕ → k → ℝ} {y : ℕ → ℝ} (hv : 0 < v) (hP : P0.PosDef) (N : ℕ) :
    (∑ t ∈ range N, (y t - φ t ⬝ᵥ center v P0 S0 φ y t)) ^ 2 ≤ (∑ t ∈ range N, size v P0 φ t) * errors v P0 S0 φ y N := by
  have h := sum_mul_sq_le_sq_mul_sq (range N) (fun t => √(size v P0 φ t)) fun t => (√(size v P0 φ t))⁻¹ * (y t - φ t ⬝ᵥ center v P0 S0 φ y t)
  have p := fun t => size_pos (φ := φ) hv hP t
  rw [sum_congr rfl fun t _ => mul_inv_cancel_left₀ (Real.sqrt_pos.2 (p t)).ne' _, sum_congr rfl fun t _ => Real.sq_sqrt (p t).le] at h
  refine h.trans (le_of_eq ?_)
  rw [errors]
  exact congrArg _ (sum_congr rfl fun t _ => by rw [mul_pow, inv_pow, Real.sq_sqrt (p t).le]; rfl)

/-- **The price of the search, if the choice is made on the way.** Foretell each pay by all keys in the running, each weighed by how well it did so far. That costs at most `2 log (1/π)` more than the key that turns out best. -/
theorem all_at_once {ι : Type*} [Fintype ι] (L π : ι → ℝ) (hπ : ∀ i, 0 < π i) (i : ι) : -2 * Real.log (∑ j, π j * Real.exp (-L j / 2)) ≤ L i + 2 * Real.log (1 / π i) := by
  have h1 : π i * Real.exp (-L i / 2) ≤ ∑ j, π j * Real.exp (-L j / 2) := single_le_sum (f := fun j => π j * Real.exp (-L j / 2)) (fun j _ => (mul_pos (hπ j) (Real.exp_pos _)).le) (mem_univ i)
  have h2 := Real.log_le_log (mul_pos (hπ i) (Real.exp_pos _)) h1
  rw [Real.log_mul (hπ i).ne' (Real.exp_pos _).ne', Real.log_exp] at h2
  rw [one_div, Real.log_inv]; linarith

/-! ### Foretelling pay and choosing acts -/

/-- **The cheaper key can be the one that knows nothing of acts.** Two places, `g = 1` and `-1`; act `a = 1` or `-1` pays `H g + ε a`. Lived: act 1 at each. Key `g` tells the pay of the place, key `a` that of the act. The first is cheaper by `4/3 (H² - ε²)`, as much as one likes, and claims the same of both acts. The second claims more for the right act at both places. -/
theorem wrong_order (H ε : ℝ) (hε : 0 < ε) :
    let y : ℕ → ℝ := fun t => if t = 0 then H + ε else -H + ε
    let place : ℕ → Unit → ℝ := fun t _ => if t = 0 then 1 else -1
    let act : ℕ → Unit → ℝ := fun _ _ => 1
    way 1 1 0 act y 2 - way 1 1 0 place y 2 = 4 / 3 * (H ^ 2 - ε ^ 2) ∧ center 1 1 0 act y 2 () * (-1) < center 1 1 0 act y 2 () * 1 := by
  intro y place act
  constructor
  · simp only [way, errors, size, sum_range_succ, sum_range_zero, center, cov, Pace.step_sub]
    simp [Belief.gain, Belief.spread, dotProduct, mulVec, vecMulVec_apply, y, place, act]
    norm_num; ring
  · simp only [center, cov, Pace.step_sub]
    simp [Belief.gain, Belief.spread, dotProduct, mulVec, vecMulVec_apply, y, act]
    norm_num; linarith

/-- **What the loss at a place asks for.** `θ` are right weights, `z b` the keys of the acts there. The act that is best by the state is short of the best by at most what the state is wrong by along the *difference of two acts' keys*. That is bounded by the doubt along it, and by how far `θ` is from the start and what it leaves over. -/
theorem at_a_place {k A : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {d : ℕ → k → ℝ} {r : ℕ → ℝ} (hv : 0 < v) (hP : P0.PosDef) (θ : k → ℝ) (N : ℕ) (z : A → k → ℝ) (a b : A)
    (ha : Reread.top (fun b => z b ⬝ᵥ Far.told v P0 w0 d r N) = z a ⬝ᵥ Far.told v P0 w0 d r N) (hb : Reread.top (fun b => z b ⬝ᵥ θ) = z b ⬝ᵥ θ) :
    let short := Reread.top (fun b => z b ⬝ᵥ θ) - z a ⬝ᵥ θ
    0 ≤ short ∧ short ^ 2 ≤ ((z b - z a) ⬝ᵥ cov v P0 d N *ᵥ (z b - z a)) * (Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range N, (r t - d t ⬝ᵥ θ) ^ 2) := by
  intro short
  obtain ⟨h1, h2⟩ := Reread.stale a b ha hb
  refine ⟨h1, le_trans ?_ (Far.far_error hv hP θ (z b - z a) N)⟩
  have e : (z b - z a) ⬝ᵥ (Far.told v P0 w0 d r N - θ) = -((z b - z a) ⬝ᵥ (θ - Far.told v P0 w0 d r N)) := by rw [← dotProduct_neg, neg_sub]
  rw [e, neg_sq]; exact pow_le_pow_left₀ h1 h2 2
end KeyPrice
end Bamdp

#print axioms Bamdp.KeyPrice.whole
#print axioms Bamdp.KeyPrice.price
#print axioms Bamdp.KeyPrice.worth_it
#print axioms Bamdp.KeyPrice.copy
#print axioms Bamdp.KeyPrice.by_heart
#print axioms Bamdp.KeyPrice.all_at_once
#print axioms Bamdp.KeyPrice.jump
#print axioms Bamdp.KeyPrice.wrong_order
#print axioms Bamdp.KeyPrice.at_a_place
#print axioms Bamdp.KeyPrice.met_part
