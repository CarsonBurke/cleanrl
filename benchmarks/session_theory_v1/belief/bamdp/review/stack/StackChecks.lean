import BamdpStack

/-!
# What presses, and what the surprise does

* `any_key`: `pressure` holds for every added key, and by the foretold sizes only. A copy of the key that is there already, which shows nothing, lowers `errors` and makes the squared errors larger.
* `gain`: what the flag "tried" takes off the errors on the way, without a price for coming down: that price the learner without the flag pays too.
* `flag`: at the Bayes claims of `tilted` the claim of a try is linear in `told`, tried or not. Only the claim of the sure act needs to know that nothing was tried yet, and by 3/10, however long the life. What hiding it costs in pay grows with the life.
* `kept`: small errors along both claims, taken as far as they go, with acts held: the claim of the act before the news stays right. The claims after good and bad news come together to 1 part in `m + 1` of their distance, with `m` acts after the news.
-/

open Finset Matrix
namespace Bamdp
namespace StackChecks
open Stack Pace Latent LifeList

abbrev one' : Unit → ℝ := fun _ => 1
abbrev y01 (t : ℕ) : ℝ := if t = 0 then 1 else 0
/-- The same without dividing by the foretold sizes. -/
noncomputable def raw {k : Type*} [Fintype k] [DecidableEq k] (v : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (N : ℕ) : ℝ := ∑ t ∈ range N, (y t - φ t ⬝ᵥ center v P0 S0 φ y t) ^ 2

theorem any_key :
    errors 1 (1 : Matrix Unit Unit ℝ) 0 (fun _ => one') y01 2 = 2 / 3 ∧ errors 1 (fromBlocks (1 : Matrix Unit Unit ℝ) 0 0 (1 : Matrix Unit Unit ℝ)) (Sum.elim 0 0) (fun _ => Sum.elim one' one') y01 2 = 3 / 5 ∧
    raw 1 (1 : Matrix Unit Unit ℝ) 0 (fun _ => one') y01 2 = 5 / 4 ∧ raw 1 (fromBlocks (1 : Matrix Unit Unit ℝ) 0 0 (1 : Matrix Unit Unit ℝ)) (Sum.elim 0 0) (fun _ => Sum.elim one' one') y01 2 = 13 / 9 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp [errors, raw, sum_range_succ, center, cov, step_sub, Belief.gain, Belief.spread, dotProduct, mulVec, vecMulVec_apply, Fintype.sum_sum_type, Matrix.one_apply, y01] <;> norm_num

theorem gain {v p q H : ℝ} (hv : 0 < v) (hp : 0 < p) (hq : 0 < q) (y : ℕ → ℝ) {N : ℕ} {U V : Finset ℕ} (hN : U ∪ V = range N) (hUV : Disjoint U V) (hV : V.Nonempty) :
    let φ : ℕ → Unit → ℝ := fun _ _ => 1
    let ψ : ℕ → Unit → ℝ := fun t _ => if t ∈ V then 1 else 0
    let e := (∑ i ∈ V, y i) / #V - center v (p • 1) (fun _ => H) φ y N ()
    v⁻¹ * (#V * e ^ 2) * (q * #V / (q * #V + v)) ≤
      errors v (p • 1) (fun _ => H) φ y N - errors v (fromBlocks (p • 1) 0 0 (q • 1)) (Sum.elim (fun _ => H) 0) (fun t => Sum.elim (φ t) (ψ t)) y N := by
  intro φ ψ e
  have pos : ∀ {p : ℝ}, 0 < p → (p • (1 : Matrix Unit Unit ℝ)).PosDef := fun hp => PosDef.one.smul hp
  have s0 : (0:ℝ) < #V := by exact_mod_cast hV.card_pos
  set w := center v (p • 1) (fun _ => H) φ y N
  set δ := e * (q * #V / (q * #V + v)) with hδ
  have en : Belief.energy (q • (1 : Matrix Unit Unit ℝ)) 0 (fun _ => δ) = δ ^ 2 / q := by
    have : (q • (1 : Matrix Unit Unit ℝ))⁻¹ = q⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ hq.ne']; simp)
    rw [Belief.energy, this]; simp [smul_mulVec, dotProduct]; field_simp
  have h1 := (pressure (S0 := fun _ : Unit => H) (φ := φ) (ψ := ψ) (y := y) hv (pos hp) (pos hq) N).1.2 ⟨(w, fun _ => δ), rfl⟩
  have h2 := errors_eq (S0 := fun _ : Unit => H) (φ := φ) (y := y) hv (pos hp) w N
  rw [show Belief.energy (cov v (p • 1) φ N) (center v (p • 1) (fun _ => H) φ y N) w = 0 by simp [Belief.energy, w], add_zero] at h2
  beta_reduce at h1
  rw [en] at h1
  have h3 : ∑ t ∈ range N, (y t - (φ t ⬝ᵥ w + ψ t ⬝ᵥ fun _ => δ)) ^ 2 = ∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2 - #V * (2 * e * δ - δ ^ 2) := by
    rw [← hN, sum_union hUV, sum_union hUV]
    have a : ∑ t ∈ U, (y t - (φ t ⬝ᵥ w + ψ t ⬝ᵥ fun _ => δ)) ^ 2 = ∑ t ∈ U, (y t - φ t ⬝ᵥ w) ^ 2 := sum_congr rfl fun t ht => by simp [ψ, dotProduct, disjoint_left.1 hUV ht]
    have b : ∑ t ∈ V, (y t - (φ t ⬝ᵥ w + ψ t ⬝ᵥ fun _ => δ)) ^ 2 = ∑ t ∈ V, ((y t - φ t ⬝ᵥ w) ^ 2 - (2 * δ * y t - (2 * δ * w () + δ ^ 2))) := sum_congr rfl fun t ht => by simp [φ, ψ, dotProduct, ht]; ring
    have c : ∑ i ∈ V, y i = #V * (e + w ()) := by simp only [e]; field_simp; ring
    rw [a, b, sum_sub_distrib, sum_sub_distrib, ← mul_sum, c, sum_const, nsmul_eq_mul]; ring
  rw [h3] at h1
  rw [h2]
  have k : v⁻¹ * (#V * (2 * e * δ - δ ^ 2)) - δ ^ 2 / q = v⁻¹ * (#V * e ^ 2) * (q * #V / (q * #V + v)) := by rw [hδ]; field_simp; ring
  have : v⁻¹ * (∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2 - #V * (2 * e * δ - δ ^ 2)) = v⁻¹ * ∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2 - v⁻¹ * (#V * (2 * e * δ - δ ^ 2)) := by ring
  rw [this] at h1; linarith

theorem flag (n : ℕ) {h good bad : List (Bool × Bool)} (h0 : saw h = none) (h1 : saw good = some true) (h2 : saw bad = some false) :
    let claim := fun h a => tilted.next h a (tilted.best (n + 2))
    claim h true = (claim good true + claim bad true) / 2 ∧ claim h false = (claim good false + claim bad false) / 2 - 3 / 10 := by
  obtain ⟨-, -, b⟩ := key_must_know
  constructor <;> simp only [Life.next, Fintype.sum_bool, b] <;> simp [tilted, tryout, rate', rest', saw, h0, h1, h2] <;> ring

/-- One act, then news `o` with chance `q o`, then `m` acts without news. `X o`: all pay from the act on. `c` is the claim before, `e o i` the errors of the `m` acts after; then the act's own error is `X o - c` less those. The mean sum of squares is least when `c` is the true mean and every error after `o` is `(X o - c) / (m + 1)`. -/
theorem kept {O : Type*} [Fintype O] {q X : O → ℝ} (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (m : ℕ) :
    let J := fun (c : ℝ) (e : O → Fin m → ℝ) => ∑ o, q o * ((X o - c - ∑ i, e o i) ^ 2 + ∑ i, e o i ^ 2)
    let μ := ∑ o, q o * X o
    let e' := fun o (_ : Fin m) => (X o - μ) / (m + 1)
    J μ e' = (∑ o, q o * (X o - μ) ^ 2) / (m + 1) ∧ (∀ c e, J μ e' ≤ J c e) ∧ ∀ o, X o - ∑ i, e' o i = μ + (X o - μ) / (m + 1) := by
  intro J μ e'
  have m0 : (0:ℝ) < m + 1 := by positivity
  have val : J μ e' = (∑ o, q o * (X o - μ) ^ 2) / (m + 1) := by
    simp only [J, e', sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; rw [sum_div]
    exact sum_congr rfl fun o _ => by field_simp; ring
  refine ⟨val, fun c e => ?_, fun o => by simp only [e', sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp; ring⟩
  have cs : ∀ o, (X o - c) ^ 2 / (m + 1) ≤ (X o - c - ∑ i, e o i) ^ 2 + ∑ i, e o i ^ 2 := fun o => by
    set a := (X o - c) / (m + 1) with ha
    have xa : X o - c = a * (m + 1) := by rw [ha]; field_simp
    have s : 0 ≤ ∑ i, (e o i - a) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
    have t : ∑ i, (e o i - a) ^ 2 = ∑ i, e o i ^ 2 - 2 * a * ∑ i, e o i + m * a ^ 2 := by
      simp only [sub_sq, sum_add_distrib, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_sum]
      congr 2; exact sum_congr rfl fun i _ => by ring
    rw [xa, show (a * (m + 1)) ^ 2 / (m + 1) = a ^ 2 * (m + 1) by field_simp]
    nlinarith [sq_nonneg (a * (m + 1) - ∑ i, e o i - a)]
  have var : ∑ o, q o * (X o - μ) ^ 2 ≤ ∑ o, q o * (X o - c) ^ 2 := by
    have : ∑ o, q o * (X o - c) ^ 2 = ∑ o, q o * (X o - μ) ^ 2 + (μ - c) ^ 2 := by
      have a : ∀ c, ∑ o, q o * (X o - c) ^ 2 = ∑ o, q o * X o ^ 2 - 2 * c * μ + c ^ 2 := fun c => by
        rw [mul_sum, ← sum_sub_distrib, ← mul_one (c ^ 2), ← h1, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
      rw [a, a]; ring
    rw [this]; linarith [sq_nonneg (μ - c)]
  rw [val]
  calc _ ≤ (∑ o, q o * (X o - c) ^ 2) / (m + 1) := div_le_div_of_nonneg_right var m0.le
    _ = ∑ o, q o * ((X o - c) ^ 2 / (m + 1)) := by rw [sum_div]; exact sum_congr rfl fun o _ => by ring
    _ ≤ _ := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (cs o) (h0 o)

end StackChecks
end Bamdp
#print axioms Bamdp.StackChecks.any_key
#print axioms Bamdp.StackChecks.gain
#print axioms Bamdp.StackChecks.flag
#print axioms Bamdp.StackChecks.kept
