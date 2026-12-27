import BamdpPaidByDoubt

/-!
# A body with states: departures and the body's own noise show all of it together

So far an act was all there was to learn about, so a departure in the act could reach every way. In a body what bears on the next state is the state AND the act, `φ = (s, a)`, and an agent departs only in `a`. Can use hide the rest?

* `turn`: let `φ` be drawn in any way at all, at most 1 long, with spread at least `κ` each way about its mean. Then doubt about all `D` ways of `φ` falls in the mean by `(κ / D) X² / (1 + X)`, and `height` by `κ / D`: as `BamdpPaidByDoubt.turn`, with `κ` in place of `u`.
* `both`: let the state be its mean and a noise `e` of spread at least `σ²` each way, the act ANY function `g` of that state with spread at most `M²` each way, and a departure of spread `u`. Then `φ` has spread at least `κ` each way, for any `κ ≤ u / 2` with `κ (2 M² + u) ≤ u σ² / 2`.
* `body`: the two together.

**Reading.** Use can hide a way of the state only by an act that goes with it, and such a way has the act in it, which the departure shows. So departures are still paid by the doubt they take away, about the whole body, with `D` the ways of state and act together; how much slower goes by `(2 M² + u) / σ²`, how strongly use answers the state's noise beside that noise. Without a departure (`u = 0`) the bound says nothing, and some use, such as acts linear in the state, does hide a way.

## Limits

* One turn only: the sum over a life, as `BamdpPaidByDoubt.paid` has it, is not joined here.
* The state must have spread of its own given what came before (`σ² > 0`). In a body without noise that has to come from earlier departures by way of the body, which isn't here.
* This is about what is learned, for a next state linear in `φ`, `φ` known, noise 1 and normal (which goes with `φ` at most 1 long only but for a small chance, or with noise cut short). What a departure costs in a body, by way of the states after it, isn't here: `P` in `BamdpPaidByDoubt` is a price a turn.
* `φ` at most 1 long: states must stay in bounds.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace BodyShows
open ShapeConvex Drawn LessToLearn PaidByDoubt

variable {d Ω : Type*} [Fintype d] [DecidableEq d] [Fintype Ω]

/-- **One turn**, `φ` drawn in any way. -/
theorem turn [Nonempty d] {R : Matrix d d ℝ} (hR : R.PosDef) {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) (p1 : ∑ o, p o = 1) {φ : Ω → d → ℝ} {κ : ℝ} (κ0 : 0 ≤ κ) (seen : ∀ y, κ * (y ⬝ᵥ y) ≤ ∑ o, p o * ((φ o - ∑ r, p r • φ r) ⬝ᵥ y) ^ 2) (short : ∀ o, φ o ⬝ᵥ φ o ≤ 1) :
    ∑ o, p o * total (R + one (φ o)) ≤ total R - κ / Fintype.card d * (total R ^ 2 / (1 + total R)) ∧ ∑ o, p o * height (total (R + one (φ o))) ≤ height (total R) - κ / Fintype.card d := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have pos : ∀ {Q : Matrix d d ℝ}, Q.PosDef → 0 < total Q := fun h => sum_pos (fun i _ => FastThenSlow.way_pos h i) univ_nonempty
  have X0 := pos hR
  have after : ∀ o, 0 < total (R + one (φ o)) := fun o => pos (hR.add_posSemidef (one_pos _))
  have b0 : 0 < ∑ o, p o * total (R + one (φ o)) := by
    obtain ⟨o, -, ho⟩ : ∃ o ∈ (univ : Finset Ω), 0 < p o := by
      by_contra g; push Not at g
      have := sum_nonpos g; linarith
    exact sum_pos' (fun o _ => mul_nonneg (p0 o) (after o).le) ⟨o, mem_univ o, mul_pos ho (after o)⟩
  set μ := ∑ r, p r • φ r with hμ
  have nought : ∑ o, p o • (φ o - μ) = 0 := by simp only [smul_sub, sum_sub_distrib, ← sum_smul, p1, one_smul, ← hμ, sub_self]
  set U := ∑ o, p o • one (φ o - μ) with hU
  have form : ∀ y, y ⬝ᵥ U *ᵥ y = ∑ o, p o * ((φ o - μ) ⬝ᵥ y) ^ 2 := fun y => by
    rw [hU, sum_mulVec, dotProduct_sum]
    exact sum_congr rfl fun o _ => by rw [smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]
  have back : ∀ o, μ + (φ o - μ) = φ o := fun o => add_sub_cancel _ _
  have c0 : 0 < 1 + total R := by linarith
  have each : ∀ i, ∑ o, p o * doubt (R + one (φ o)) (Pi.single i 1) ≤ doubt R (Pi.single i 1) - κ * doubt R (Pi.single i 1) ^ 2 / (1 + total R) := fun i => by
    have h := step (δ := total R) hR p1 p0 μ nought hU.symm X0.le (fun y => by
      rw [form, mul_sum]
      refine sum_le_sum fun o _ => ?_
      rw [back]
      have q : doubt R (φ o) ≤ total R := (FastThenSlow.no_more hR _).trans (mul_le_of_le_one_left X0.le (short o))
      have := mul_le_mul_of_nonneg_left q (mul_nonneg (p0 o) (sq_nonneg ((φ o - μ) ⬝ᵥ y)))
      linarith) (Pi.single i 1)
    simp only [back] at h
    refine h.trans (sub_le_sub_left (div_le_div_of_nonneg_right ?_ c0.le) _)
    rw [form]
    refine le_trans (mul_le_mul_of_nonneg_left ?_ κ0) (seen _)
    have e : doubt R (Pi.single i 1) = (R⁻¹ *ᵥ Pi.single i 1) i := by unfold doubt; simp
    rw [e, dotProduct]
    simpa [pow_two] using single_le_sum (f := fun j => (R⁻¹ *ᵥ Pi.single i 1) j * (R⁻¹ *ᵥ Pi.single i 1) j) (fun j _ => mul_self_nonneg _) (mem_univ i)
  have h1 : ∑ o, p o * total (R + one (φ o)) ≤ total R - κ / Fintype.card d * (total R ^ 2 / (1 + total R)) := by
    have e : ∑ o, p o * total (R + one (φ o)) = ∑ i, ∑ o, p o * doubt (R + one (φ o)) (Pi.single i 1) := by
      simp only [total, mul_sum]; exact sum_comm
    rw [e]
    refine (sum_le_sum fun i _ => each i).trans ?_
    rw [sum_sub_distrib]
    refine sub_le_sub_left ?_ _
    have cs := sum_mul_sq_le_sq_mul_sq (univ : Finset d) (fun _ => (1 : ℝ)) fun i => doubt R (Pi.single i 1)
    simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at cs
    change total R ^ 2 ≤ _ at cs
    rw [← sum_div, ← mul_sum, div_mul_div_comm, div_le_div_iff₀ (by positivity) c0]
    have := mul_le_mul_of_nonneg_left cs (mul_nonneg κ0 c0.le)
    linarith
  refine ⟨h1, (height_mean p0 p1 after b0).trans ?_⟩
  have := FastThenSlow.even X0 b0 (by positivity) h1
  unfold height; linarith

variable {k n Ξ S : Type*} [Fintype k] [DecidableEq k] [Fintype n] [DecidableEq n] [Fintype Ξ] [Fintype S]

/-- State and act: the state is `μ + e i`, the act what use makes of it, and a departure. -/
def feature (μ : k → ℝ) (e : Ξ → k → ℝ) (g : Ξ → n → ℝ) (w : S → n → ℝ) (o : Ξ × S) : k ⊕ n → ℝ := Sum.elim (μ + e o.1) (g o.1 + w o.2)

/-- **Use can't hide the state** where it departs in the act. -/
theorem both {r : Ξ → ℝ} (r0 : ∀ i, 0 ≤ r i) (r1 : ∑ i, r i = 1) {p : S → ℝ} (p1 : ∑ s, p s = 1) (μ : k → ℝ) {e : Ξ → k → ℝ} (e0 : ∑ i, r i • e i = 0) {w : S → n → ℝ} (w0 : ∑ s, p s • w s = 0) (g : Ξ → n → ℝ)
    {u v m κ : ℝ} (u0 : 0 ≤ u) (m0 : 0 ≤ m)
    (noise : ∀ y, v * (y ⬝ᵥ y) ≤ ∑ i, r i * (e i ⬝ᵥ y) ^ 2) (departs : ∀ y, u * (y ⬝ᵥ y) ≤ ∑ s, p s * (w s ⬝ᵥ y) ^ 2) (answers : ∀ y, ∑ i, r i * ((g i - ∑ j, r j • g j) ⬝ᵥ y) ^ 2 ≤ m * (y ⬝ᵥ y))
    (k1 : κ ≤ u / 2) (k2 : κ * (2 * m + u) ≤ u * v / 2) (y : k ⊕ n → ℝ) :
    κ * (y ⬝ᵥ y) ≤ ∑ o : Ξ × S, r o.1 * p o.2 * ((feature μ e g w o - ∑ q : Ξ × S, (r q.1 * p q.2) • feature μ e g w q) ⬝ᵥ y) ^ 2 := by
  set gm := ∑ j, r j • g j with hgm
  have mid : ∑ q : Ξ × S, (r q.1 * p q.2) • feature μ e g w q = Sum.elim μ gm := by
    ext z
    rw [Fintype.sum_prod_type]
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rcases z with z | z
    · have h := congrFun e0 z
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at h
      simp only [feature, Sum.elim_inl, Pi.add_apply]
      have : ∀ i, ∑ s, r i * p s * (μ z + e i z) = r i * μ z + r i * e i z := fun i => by
        rw [← sum_mul, ← mul_sum, p1]; ring
      simp only [this, sum_add_distrib, ← sum_mul, r1, h]; ring
    · have h := congrFun w0 z
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at h
      simp only [feature, Sum.elim_inr, Pi.add_apply, hgm, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      refine sum_congr rfl fun i _ => ?_
      have : ∀ s, r i * p s * (g i z + w s z) = r i * g i z * p s + r i * (p s * w s z) := fun s => by ring
      simp only [this, sum_add_distrib, ← mul_sum, p1, h]; ring
  set P : k → ℝ := fun i => y (Sum.inl i)
  set Q : n → ℝ := fun i => y (Sum.inr i)
  have yy : y ⬝ᵥ y = P ⬝ᵥ P + Q ⬝ᵥ Q := by simp only [dotProduct, Fintype.sum_sum_type, P, Q]
  have PP : 0 ≤ P ⬝ᵥ P := sum_nonneg fun i _ => mul_self_nonneg _
  have QQ : 0 ≤ Q ⬝ᵥ Q := sum_nonneg fun i _ => mul_self_nonneg _
  have dot : ∀ o : Ξ × S, (feature μ e g w o - Sum.elim μ gm) ⬝ᵥ y = (e o.1 ⬝ᵥ P + (g o.1 - gm) ⬝ᵥ Q) + w o.2 ⬝ᵥ Q := fun o => by
    simp only [dotProduct, Fintype.sum_sum_type, feature, Pi.sub_apply, Sum.elim_inl, Sum.elim_inr, Pi.add_apply, P, Q]
    rw [add_assoc, ← sum_add_distrib]
    congr 1 <;> exact sum_congr rfl fun _ _ => by ring
  have flat : ∑ s, p s * (w s ⬝ᵥ Q) = 0 := by
    have : (∑ s, p s • w s) ⬝ᵥ Q = 0 := by rw [w0, zero_dotProduct]
    rw [sum_dotProduct] at this
    simpa only [smul_dotProduct, smul_eq_mul] using this
  rw [mid]
  simp only [dot]
  rw [Fintype.sum_prod_type]
  have inner : ∀ i, ∑ s, r i * p s * ((e i ⬝ᵥ P + (g i - gm) ⬝ᵥ Q) + w s ⬝ᵥ Q) ^ 2 = r i * (e i ⬝ᵥ P + (g i - gm) ⬝ᵥ Q) ^ 2 + r i * ∑ s, p s * (w s ⬝ᵥ Q) ^ 2 := fun i => by
    have : ∀ s, r i * p s * ((e i ⬝ᵥ P + (g i - gm) ⬝ᵥ Q) + w s ⬝ᵥ Q) ^ 2 = r i * (e i ⬝ᵥ P + (g i - gm) ⬝ᵥ Q) ^ 2 * p s + 2 * r i * (e i ⬝ᵥ P + (g i - gm) ⬝ᵥ Q) * (p s * (w s ⬝ᵥ Q)) + r i * (p s * (w s ⬝ᵥ Q) ^ 2) := fun s => by ring
    simp only [this, sum_add_distrib, ← mul_sum, p1, flat]; ring
  simp only [inner, sum_add_distrib, ← sum_mul, r1, one_mul]
  have hN := noise P
  have hA := answers Q
  have hW := departs Q
  set A := ∑ i, r i * (e i ⬝ᵥ P + (g i - gm) ⬝ᵥ Q) ^ 2 with hAdef
  have A0 : 0 ≤ A := sum_nonneg fun i _ => mul_nonneg (r0 i) (sq_nonneg _)
  have half : v * (P ⬝ᵥ P) / 2 - m * (Q ⬝ᵥ Q) ≤ A := by
    have : ∑ i, r i * (e i ⬝ᵥ P) ^ 2 ≤ 2 * A + 2 * ∑ i, r i * ((g i - gm) ⬝ᵥ Q) ^ 2 := by
      rw [hAdef, mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      nlinarith [mul_nonneg (r0 i) (sq_nonneg (e i ⬝ᵥ P + 2 * ((g i - gm) ⬝ᵥ Q)))]
    linarith
  rw [yy]
  rcases (add_nonneg (mul_nonneg zero_le_two m0) u0).eq_or_lt with z | c0
  · have u1 : u = 0 := by linarith
    have : κ ≤ 0 := by linarith
    have := mul_nonneg (neg_nonneg.2 this) (add_nonneg PP QQ)
    rw [u1] at hW; linarith
  · set t := u / (2 * m + u) with ht
    have t0 : 0 ≤ t := by positivity
    have t1 : t ≤ 1 := by rw [ht, div_le_one c0]; linarith
    have tm : t * m ≤ u / 2 := by rw [ht, div_mul_eq_mul_div, div_le_iff₀ c0]; nlinarith
    have tv : κ ≤ t * v / 2 := by
      have : t * v / 2 = u * v / 2 / (2 * m + u) := by rw [ht]; field_simp
      rw [this, le_div_iff₀ c0]; exact k2
    have h1 := mul_le_mul_of_nonneg_left half t0
    have h2 := mul_le_mul_of_nonneg_right t1 A0
    have h3 := mul_le_mul_of_nonneg_right tm QQ
    have h4 := mul_le_mul_of_nonneg_right tv PP
    have h5 := mul_le_mul_of_nonneg_right k1 QQ
    linarith

/-- **Doubt about the whole body falls**, whatever function of the state use is. -/
theorem body [Nonempty (k ⊕ n)] {R : Matrix (k ⊕ n) (k ⊕ n) ℝ} (hR : R.PosDef) {r : Ξ → ℝ} (r0 : ∀ i, 0 ≤ r i) (r1 : ∑ i, r i = 1) {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) (μ : k → ℝ) {e : Ξ → k → ℝ} (e0 : ∑ i, r i • e i = 0) {w : S → n → ℝ} (w0 : ∑ s, p s • w s = 0) (g : Ξ → n → ℝ)
    {u v m κ : ℝ} (u0 : 0 ≤ u) (m0 : 0 ≤ m)
    (noise : ∀ y, v * (y ⬝ᵥ y) ≤ ∑ i, r i * (e i ⬝ᵥ y) ^ 2) (departs : ∀ y, u * (y ⬝ᵥ y) ≤ ∑ s, p s * (w s ⬝ᵥ y) ^ 2) (answers : ∀ y, ∑ i, r i * ((g i - ∑ j, r j • g j) ⬝ᵥ y) ^ 2 ≤ m * (y ⬝ᵥ y))
    (κ0 : 0 ≤ κ) (k1 : κ ≤ u / 2) (k2 : κ * (2 * m + u) ≤ u * v / 2) (short : ∀ o, feature μ e g w o ⬝ᵥ feature μ e g w o ≤ 1) :
    ∑ o : Ξ × S, r o.1 * p o.2 * height (total (R + one (feature μ e g w o))) ≤ height (total R) - κ / Fintype.card (k ⊕ n) := by
  have q1 : ∑ o : Ξ × S, r o.1 * p o.2 = 1 := by
    rw [Fintype.sum_prod_type]; simp only [← mul_sum, p1, mul_one, r1]
  have seen := both r0 r1 p1 μ e0 w0 g u0 m0 noise departs answers k1 k2
  have h := turn (p := fun o : Ξ × S => r o.1 * p o.2) (φ := feature μ e g w) hR (fun o => mul_nonneg (r0 o.1) (p0 o.2)) q1 κ0 seen short
  exact h.2

end BodyShows
end Bamdp
#print axioms Bamdp.BodyShows.turn
#print axioms Bamdp.BodyShows.both
#print axioms Bamdp.BodyShows.body
