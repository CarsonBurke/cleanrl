import BamdpFastThenSlow

/-!
# Departures are paid by the doubt they take away

One steady departure for a whole life (`BamdpFastThenSlow.life`) pays long after there is little left to learn. Here an agent departs, by draws of mean square `u` each way at price `P` a turn, just while more than `x` is left to learn. Use is any rule (`Use`), with acts at most 1 long while it departs (`Short`).

* `leaves`: where `X` was left to learn, one act leaves at least `X / (1 + X)`.
* `turn`: on the scale `height = log X - 1 / X` each departing turn goes down in the mean by at least `u / D`, whatever use does. So all departures of a life together cost at most `P D / u` times the height gone down, however they are spread.
* `paid`: doubt and prices over `n` turns are at most `n x + (D / u) X₀ + (P + 1) (D / u) (height X₀ - height (x / (1 + x)))`.
* `life`: with `K = (P + 1) D / u` and `x = √(K / T)`, at most `2 √(K T) + K (1 + log (X₀ (1 + √(T / K)))) + (D / u) X₀`.

**Reading.** The root of `T` now carries no `X₀` and no log. For noise `v` (doubt and price put beside it, by hand) the first term is `2 √(v T (P + v) D / u)`: with little noise what a life loses hardly grows with its length. What use costs beside its best is not in `pays`.

That it ends at `x` is a way to PROVE how little exploring need cost, not a rule for an agent. With use that acts as near its best as doubt allows it is one way to live among those open to an agent, so the way that loses least over the life loses no more. That one departs where the fall in all later loss, later acts answering, covers the price, and it may pause and begin again: when to look comes out of the one sum.

In a small simulation (`D` 1, 4, 6, noise 1 to .0001, up to 1e5 turns, 54 cells) the bound held, at 1.4 to 410 times the loss, nearest at noise 1; departing until `x` beat one steady departure in all.

## Limits

* An upper side. The first part, `(D / u) X₀` and `K log`, doesn't fall with the noise as the root does (its log grows): at very little noise a few looks at the start can do better, at noise 1 they did far worse.
* It says something only for lives long enough: in that simulation from about 100 turns for `D = 1`, 1000 to 1750 for `D = 4`, 2000 to 4000 for `D = 6`.
* That departures leave use less room isn't counted; in the simulation it was at most about 1.5 % of the loss.
* `x` is fit to `T`, `P`, `u`, and what is left to learn is known to the agent (normal noise and prior, linear, noise 1, one joint of `D` ways).
* Use goes by the draws; by news too with noise and hidden part held fixed, as in `BamdpAnyLife`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace PaidByDoubt
open ShapeConvex Drawn LessToLearn CheapForecast

universe v₁ v₂
variable {d : Type v₁} {S : Type v₂} [Fintype d] [DecidableEq d] [Fintype S]

lemma way {R : Matrix d d ℝ} (hR : R.PosDef) (a : d → ℝ) (i : d) : (a ⬝ᵥ R⁻¹ *ᵥ Pi.single i 1) ^ 2 ≤ doubt R (Pi.single i 1) * doubt R a := by
  have M0 := FastThenSlow.way_pos hR i
  set M := doubt R (Pi.single i 1)
  set z := R⁻¹ *ᵥ (Pi.single i 1 : d → ℝ)
  set r := a ⬝ᵥ z with hr
  have h := below hR a ((r / M) • z)
  have f : z ⬝ᵥ R *ᵥ z = M := by simp only [z]; rw [back hR, dotProduct_comm]; rfl
  rw [mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, f, ← hr] at h
  simp only [smul_eq_mul] at h
  have e : 2 * (r / M * r) - r / M * (r / M * M) = r ^ 2 / M := by field_simp; ring
  rw [e, div_le_iff₀ M0] at h; linarith

/-- **One act leaves at least this much.** -/
theorem leaves {R : Matrix d d ℝ} (hR : R.PosDef) {a : d → ℝ} (short : a ⬝ᵥ a ≤ 1) : total R / (1 + total R) ≤ total (R + one a) := by
  have X0 : 0 ≤ total R := AnyLife.total_nonneg hR
  have q : doubt R a ≤ total R := (FastThenSlow.no_more hR a).trans (mul_le_of_le_one_left X0 short)
  set X := total R with hX
  have c : 0 < 1 + X := by linarith
  have hS : (R + one a).PosDef := hR.add_posSemidef (one_pos a)
  have each : ∀ i, 2 * (1 + X)⁻¹ * doubt R (Pi.single i 1) - (1 + X)⁻¹ ^ 2 * (doubt R (Pi.single i 1) * (1 + X)) ≤ doubt (R + one a) (Pi.single i 1) := fun i => by
    refine le_trans ?_ (below hS (Pi.single i 1) ((1 + X)⁻¹ • R⁻¹ *ᵥ Pi.single i 1))
    have f : (R⁻¹ *ᵥ (Pi.single i 1 : d → ℝ)) ⬝ᵥ R *ᵥ (R⁻¹ *ᵥ Pi.single i 1) = doubt R (Pi.single i 1) := by rw [back hR, dotProduct_comm]; rfl
    have g : (Pi.single i 1 : d → ℝ) ⬝ᵥ R⁻¹ *ᵥ Pi.single i 1 = doubt R (Pi.single i 1) := rfl
    rw [mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, add_mulVec, dotProduct_add, one_form, f, g]
    simp only [smul_eq_mul]
    have w := (way hR a i).trans (mul_le_mul_of_nonneg_left q (FastThenSlow.way_pos hR i).le)
    nlinarith [mul_le_mul_of_nonneg_left w (sq_nonneg (1 + X)⁻¹)]
  have h := sum_le_sum fun i (_ : i ∈ (univ : Finset d)) => each i
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum, ← sum_mul] at h
  change 2 * (1 + X)⁻¹ * X - (1 + X)⁻¹ ^ 2 * (X * (1 + X)) ≤ _ at h
  have e : 2 * (1 + X)⁻¹ * X - (1 + X)⁻¹ ^ 2 * (X * (1 + X)) = X / (1 + X) := by field_simp; ring
  rwa [e] at h

/-- What is left to learn, on the scale where a departure takes an even step. -/
noncomputable def height (x : ℝ) : ℝ := Real.log x - 1 / x

lemma height_mono {x y : ℝ} (x0 : 0 < x) (h : x ≤ y) : height x ≤ height y :=
  sub_le_sub (Real.log_le_log x0 h) (one_div_le_one_div_of_le x0 h)

lemma height_mean {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) {X : S → ℝ} (X0 : ∀ s, 0 < X s) (b0 : 0 < ∑ s, p s * X s) : ∑ s, p s * height (X s) ≤ height (∑ s, p s * X s) := by
  set b := ∑ s, p s * X s with hb
  have tan : ∀ s, height (X s) ≤ height b + (1 / b + 1 / b ^ 2) * (X s - b) := fun s => by
    have h := Real.log_le_sub_one_of_pos (div_pos (X0 s) b0)
    rw [Real.log_div (X0 s).ne' b0.ne'] at h
    have h2 : 0 ≤ (X s - b) ^ 2 / (X s * b ^ 2) := by have := X0 s; positivity
    have e : (X s - b) ^ 2 / (X s * b ^ 2) = 1 / X s - 1 / b + 1 / b ^ 2 * (X s - b) := by have := X0 s; field_simp; ring
    have e2 : X s / b - 1 = 1 / b * (X s - b) := by field_simp
    unfold height; rw [e] at h2; rw [e2] at h; linarith
  refine (sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (tan s) (p0 s)).trans (le_of_eq ?_)
  have e : ∀ s, p s * (height b + (1 / b + 1 / b ^ 2) * (X s - b)) = p s * (height b - (1 / b + 1 / b ^ 2) * b) + (1 / b + 1 / b ^ 2) * (p s * X s) := fun s => by ring
  rw [sum_congr rfl fun s _ => e s, sum_add_distrib, ← sum_mul, p1, ← mul_sum, ← hb]; ring

/-- One departing turn: the doubt, and its height, after it. -/
theorem turn [Nonempty d] {R : Matrix d d ℝ} (hR : R.PosDef) {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) {w : S → d → ℝ} (m : d → ℝ) (nought : ∑ s, p s • w s = 0) {u : ℝ} (u0 : 0 ≤ u) (shape : ∑ s, p s • one (w s) = u • (1 : Matrix d d ℝ)) (short : ∀ s, (m + w s) ⬝ᵥ (m + w s) ≤ 1) :
    ∑ s, p s * total (R + one (m + w s)) ≤ total R - u / Fintype.card d * (total R ^ 2 / (1 + total R)) ∧ ∑ s, p s * height (total (R + one (m + w s))) ≤ height (total R) - u / Fintype.card d := by
  have pos : ∀ {Q : Matrix d d ℝ}, Q.PosDef → 0 < total Q := fun h => sum_pos (fun i _ => FastThenSlow.way_pos h i) univ_nonempty
  have X0 := pos hR
  have after : ∀ s, 0 < total (R + one (m + w s)) := fun s => pos (hR.add_posSemidef (one_pos _))
  have b0 : 0 < ∑ s, p s * total (R + one (m + w s)) := by
    obtain ⟨s, -, hs⟩ : ∃ s ∈ (univ : Finset S), 0 < p s := by
      by_contra g; push Not at g
      have := sum_nonpos g; linarith
    exact sum_pos' (fun s _ => mul_nonneg (p0 s) (after s).le) ⟨s, mem_univ s, mul_pos hs (after s)⟩
  have h1 : ∑ s, p s * total (R + one (m + w s)) ≤ total R - u / Fintype.card d * (total R ^ 2 / (1 + total R)) := by
    refine (all_ways (δ := total R) hR p1 p0 m nought u0 shape X0.le fun y => ?_).trans (le_of_eq ?_)
    · rw [← shape, sum_mulVec, dotProduct_sum, mul_sum]
      refine sum_le_sum fun s _ => ?_
      rw [smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]
      have q : doubt R (m + w s) ≤ total R := (FastThenSlow.no_more hR _).trans (mul_le_of_le_one_left X0.le (short s))
      have := mul_le_mul_of_nonneg_left q (mul_nonneg (p0 s) (sq_nonneg (w s ⬝ᵥ y)))
      linarith
    · have : 0 < 1 + total R := by linarith
      field_simp
  refine ⟨h1, (height_mean p0 p1 after b0).trans ?_⟩
  have := FastThenSlow.even X0 b0 (by positivity) h1
  unfold height; linarith

/-- Use for `n` turns: an act now, and what follows on each draw. -/
def Use (d : Type v₁) (S : Type v₂) : ℕ → Type (max v₁ v₂)
  | 0 => PUnit
  | n + 1 => (d → ℝ) × (S → Use d S n)

/-- While more than `x` is left to learn each act, with any departure on it, is at most 1 long. After that acts are free. -/
def Short (w : S → d → ℝ) (x : ℝ) : (n : ℕ) → Use d S n → Matrix d d ℝ → Prop
  | 0, _, _ => True
  | n + 1, g, R => x < total R → (∀ s, (g.1 + w s) ⬝ᵥ (g.1 + w s) ≤ 1) ∧ ∀ s, Short w x n (g.2 s) (R + one (g.1 + w s))

open Classical in
/-- Doubt and prices from here on, in the mean, if the agent departs, at price `P`, just while more than `x` is left to learn. -/
noncomputable def pays (p : S → ℝ) (w : S → d → ℝ) (P x : ℝ) : (n : ℕ) → Use d S n → Matrix d d ℝ → ℝ
  | 0, _, _ => 0
  | n + 1, g, R => total R + if x < total R then P + ∑ s, p s * pays p w P x n (g.2 s) (R + one (g.1 + w s)) else ∑ s, p s * pays p w P x n (g.2 s) (R + one g.1)

/-- Below `x` nothing more is paid but `x` a turn. -/
lemma below_it {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) {w : S → d → ℝ} {P x : ℝ} : ∀ (n : ℕ) (g : Use d S n) {R : Matrix d d ℝ}, R.PosDef → total R ≤ x → pays p w P x n g R ≤ n * x
  | 0, _, _, _, _ => by simp [pays]
  | n + 1, g, R, hR, h => by
    unfold pays
    rw [ite_eq_right (not_lt.2 h)]
    have := sum_le_sum fun s (_ : s ∈ (univ : Finset S)) => mul_le_mul_of_nonneg_left (below_it p0 p1 (w := w) (P := P) n (g.2 s) (hR.add_posSemidef (one_pos g.1)) ((AnyLife.total_one hR g.1).trans h)) (p0 s)
    rw [← sum_mul, p1] at this
    push_cast; linarith

/-- **Departures are paid by the doubt they take away**, whatever use does. -/
theorem paid [Nonempty d] {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) {w : S → d → ℝ} (nought : ∑ s, p s • w s = 0) {u : ℝ} (u0 : 0 < u) (shape : ∑ s, p s • one (w s) = u • (1 : Matrix d d ℝ)) {P x : ℝ} (P0 : 0 ≤ P) (x0 : 0 < x) :
    ∀ (n : ℕ) (g : Use d S n) {R : Matrix d d ℝ}, Short w x n g R → R.PosDef → x < total R →
      pays p w P x n g R ≤ n * x + Fintype.card d / u * total R + (P + 1) * (Fintype.card d / u) * (height (total R) - height (x / (1 + x)))
  | 0, _, R, _, hR, h => by
    have y : x / (1 + x) ≤ total R := (div_le_self x0.le (by linarith)).trans h.le
    have := height_mono (by positivity) y
    have : 0 ≤ (P + 1) * (Fintype.card d / u) * (height (total R) - height (x / (1 + x))) := mul_nonneg (by positivity) (by linarith)
    have : 0 ≤ Fintype.card d / u * total R := mul_nonneg (by positivity) (x0.trans h).le
    simp only [pays]; push_cast; linarith
  | n + 1, g, R, sh, hR, h => by
    have sh := sh h
    have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
    unfold pays
    rw [ite_eq_left h]
    have X0 := x0.trans h
    set k := Fintype.card d / u with hk
    have k0 : 0 < k := by positivity
    set y := x / (1 + x) with hy
    have next : ∀ s, pays p w P x n (g.2 s) (R + one (g.1 + w s)) ≤ n * x + k * total (R + one (g.1 + w s)) + (P + 1) * k * (height (total (R + one (g.1 + w s))) - height y) := fun s => by
      have hQ : (R + one (g.1 + w s)).PosDef := hR.add_posSemidef (one_pos _)
      by_cases q : x < total (R + one (g.1 + w s))
      · exact paid p0 p1 nought u0 shape P0 x0 n (g.2 s) (sh.2 s) hQ q
      · have l1 : y ≤ total (R + one (g.1 + w s)) := by
          refine le_trans ?_ (leaves hR (sh.1 s))
          rw [hy, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
        have l2 := height_mono (by positivity) l1
        have : 0 ≤ (P + 1) * k * (height (total (R + one (g.1 + w s))) - height y) := mul_nonneg (by positivity) (by linarith)
        have : 0 ≤ k * total (R + one (g.1 + w s)) := mul_nonneg k0.le (AnyLife.total_nonneg hQ)
        have := below_it p0 p1 (w := w) (P := P) n (g.2 s) hQ (not_lt.1 q)
        linarith
    have a := sum_le_sum fun s (_ : s ∈ (univ : Finset S)) => mul_le_mul_of_nonneg_left (next s) (p0 s)
    have e : ∀ s, p s * (n * x + k * total (R + one (g.1 + w s)) + (P + 1) * k * (height (total (R + one (g.1 + w s))) - height y))
        = p s * (n * x - (P + 1) * k * height y) + k * (p s * total (R + one (g.1 + w s))) + (P + 1) * k * (p s * height (total (R + one (g.1 + w s)))) := fun s => by ring
    rw [sum_congr rfl fun s _ => e s, sum_add_distrib, sum_add_distrib, ← sum_mul, p1, ← mul_sum, ← mul_sum] at a
    obtain ⟨t1, t2⟩ := turn hR p0 p1 g.1 nought u0.le shape sh.1
    have b1 := mul_le_mul_of_nonneg_left t1 k0.le
    have b2 := mul_le_mul_of_nonneg_left t2 (by positivity : 0 ≤ (P + 1) * k)
    have ku : k * (u / Fintype.card d) = 1 := by rw [hk]; field_simp
    have c1 : k * (total R - u / Fintype.card d * (total R ^ 2 / (1 + total R))) = k * total R - total R ^ 2 / (1 + total R) := by
      rw [mul_sub, ← mul_assoc, ku, one_mul]
    have c2 : (P + 1) * k * (height (total R) - u / Fintype.card d) = (P + 1) * k * height (total R) - (P + 1) := by
      rw [mul_sub, mul_assoc (P + 1) k (u / _), ku, mul_one]
    have c3 : total R - total R ^ 2 / (1 + total R) ≤ 1 := by
      have : total R - total R ^ 2 / (1 + total R) = total R / (1 + total R) := by field_simp; ring
      rw [this, div_le_one (by linarith)]; linarith
    rw [c1] at b1; rw [c2] at b2
    push_cast; linarith

/-- **A whole life**: `K` is the price of one even step down, and stopping is fit to the length. -/
theorem life [Nonempty d] {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) {w : S → d → ℝ} (nought : ∑ s, p s • w s = 0) {u : ℝ} (u0 : 0 < u) (shape : ∑ s, p s • one (w s) = u • (1 : Matrix d d ℝ)) {P : ℝ} (P0 : 0 ≤ P) {T : ℕ} (T0 : 0 < T)
    {K x : ℝ} (hK : K = (P + 1) * (Fintype.card d / u)) (hx : x = √(K / T)) (g : Use d S T) {R : Matrix d d ℝ} (sh : Short w x T g R) (hR : R.PosDef) (much : x < total R) :
    pays p w P x T g R ≤ 2 * √(K * T) + K * (1 + Real.log (total R * (1 + √(T / K)))) + Fintype.card d / u * total R := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have t0 : (0 : ℝ) < T := by exact_mod_cast T0
  have K0 : 0 < K := by rw [hK]; positivity
  have x0 : 0 < x := by rw [hx]; positivity
  have X0 := x0.trans much
  have h := paid p0 p1 nought u0 shape P0 x0 T g sh hR much
  rw [← hK] at h
  have xx : x * x = K / T := by rw [hx]; exact Real.mul_self_sqrt (by positivity)
  have e1 : √(K * T) = T * x := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    have : T * x * (T * x) = T * T * (x * x) := by ring
    rw [this, xx]; field_simp
  have e2 : √(T / K) = 1 / x := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    have : 1 / x * (1 / x) = 1 / (x * x) := by field_simp
    rw [this, xx]; field_simp
  have e3 : K * (1 / x) = T * x := by
    have : K = T * (x * x) := by rw [xx]; field_simp
    rw [this]; field_simp
  have e4 : height (x / (1 + x)) = - Real.log (1 + 1 / x) - (1 + 1 / x) := by
    unfold height
    have : x / (1 + x) = (1 + 1 / x)⁻¹ := by field_simp; ring
    rw [this, Real.log_inv, one_div (_)⁻¹, inv_inv]
  have e5 : height (total R) ≤ Real.log (total R) := by unfold height; have : 0 < 1 / total R := by positivity
                                                        linarith
  rw [e4] at h
  rw [e1, e2, Real.log_mul X0.ne' (by positivity)]
  have := mul_le_mul_of_nonneg_left e5 K0.le
  have e6 : T * x = K * (1 / x) := e3.symm
  nlinarith

end PaidByDoubt
end Bamdp
#print axioms Bamdp.PaidByDoubt.leaves
#print axioms Bamdp.PaidByDoubt.turn
#print axioms Bamdp.PaidByDoubt.paid
#print axioms Bamdp.PaidByDoubt.life
