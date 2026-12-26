import BamdpFullBeliefAny

/-!
# A reading of `BamdpFullBeliefAny`: `rough` gone, and what any agent loses in the same body

**In short.** `rough²` can go. For any `Fair` agent, any mean in the prior, any `θ > 0` (`fair_tight`), act `T` may lose in the world `w`

    4 (1 + θ) Y² tr(E (T (E w)(E w)ᵀ + T W + √(8 T) Y E)⁻¹) + 9/8 (1 + 1/θ) d J (w · E w + tr(Q W)) / T,

`J` a number that holds the kicks' fourth moments (`Mild`; at most 4 times how many there are, `mild_any`; 3 for signs, by hand). The doubt in the pay falls as the belief does, so its sum over a life is a log, and only that log knows how large the pay is.

And any agent at all, on any record, by lots if it likes, has a floor in that very body, the pay seen with normal chance (`floor_any`: questions put to it that hang on the world, as many bits as it must learn). With `m` the number of directions the kicks tell nothing of, which every body has with no axes shared (`every_body`):

    m >= 2   at least (m - 1) Y √N / 2        `floor_open`     at most 3 (1 + θ) m Y √N      `fair_dark`
    m = 1    order Y^(3/2) N^(1/4)            `floor_lone`     order Y^(3/2) N^(1/4)          `fair_lone_any`
    m = 0    order Y² d² log N / size         `floor_log`      order Y² d log N / least kick  `fair_dark`

each but for a log or what `N` isn't in. So for `m >= 2` no agent beats a `Fair` one by more than `6 (1 + θ) m / (m - 1)` and a log (`beside_any`): no `N`, `d`, `Y`, `Q` or kicks in the factor. For `m <= 1` the order in `N` is right in every body, the factor hangs on the body and the prior.

`paid`: what an act falls short of is the whole of what one who is told is paid more. `coin_same`: the coins know nothing of the kicks, `N` or `Y`.

**Limits.** In the mean over a normal prior, `R = 0`, `B` with an inverse, `Q` and `Y` known, as in the file read. `fair_lone_any` wants a prior round nought, the others don't. An agent on another record must be able to read the belief off it (`Keeps`): so do all that keep every act and pay.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace FullBeliefAny
namespace Checks
open NearBestMoves OnePrice LinearBody FullBelief Gaussian Body

/-! ### Fourth powers of a sum of lots -/

section Fourth
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- A sum of signs beside a fixed part: its fourth power is in the mean at most 3 times its square's mean squared. -/
lemma toss_four (y : k → ℝ) (a : ℝ) (s : Finset k) : toss (fun ε => (a + ∑ j ∈ s, y j * sgn (ε j)) ^ 4) ≤ 3 * (a ^ 2 + ∑ j ∈ s, y j ^ 2) ^ 2 := by
  induction s using Finset.induction_on with
  | empty => simp only [sum_empty, add_zero, toss_const]; nlinarith [sq_nonneg (a ^ 2)]
  | insert j s hj ih =>
    set R : (k → Bool) → ℝ := fun ε => a + ∑ i ∈ s, y i * sgn (ε i) with hR
    have hflip : ∀ ε, R (Function.update ε j (!ε j)) = R ε := fun ε => by
      simp only [hR]; congr 1
      refine sum_congr rfl fun i hi => ?_
      have : i ≠ j := fun h => hj (by rw [← h]; exact hi)
      rw [Function.update_of_ne this]
    have odd : toss (fun ε => sgn (ε j) * (4 * R ε ^ 3 * y j + 4 * R ε * y j ^ 3)) = 0 := toss_odd j fun ε => by
      rw [hflip, Function.update_self, sgn_not]; ring
    have sq : toss (fun ε => R ε ^ 2) = a ^ 2 + ∑ i ∈ s, y i ^ 2 := by
      have h := toss_sq a (fun i => if i ∈ s then y i else 0)
      have e : ∀ ε : k → Bool, ∑ i, (if i ∈ s then y i else 0) * sgn (ε i) = ∑ i ∈ s, y i * sgn (ε i) := fun ε => by
        simp only [ite_mul, zero_mul]; rw [sum_ite_mem, univ_inter]
      simp only [e] at h
      simp only [hR]; rw [h]; congr 1
      simp only [ite_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]; rw [sum_ite_mem, univ_inter]
    have e : ∀ ε : k → Bool, (a + ∑ i ∈ insert j s, y i * sgn (ε i)) ^ 4 = (R ε ^ 4 + (6 * y j ^ 2) * R ε ^ 2 + y j ^ 4) + sgn (ε j) * (4 * R ε ^ 3 * y j + 4 * R ε * y j ^ 3) := fun ε => by
      rw [sum_insert hj]
      have h1 : a + (y j * sgn (ε j) + ∑ i ∈ s, y i * sgn (ε i)) = R ε + y j * sgn (ε j) := by simp only [hR]; ring
      have h2 : sgn (ε j) ^ 2 = 1 := by rw [_root_.sq, sgn_sq]
      rw [h1]; linear_combination (6 * R ε ^ 2 * y j ^ 2 + 4 * R ε * y j ^ 3 * sgn (ε j) + y j ^ 4 * (sgn (ε j) ^ 2 + 1)) * h2
    simp only [e]
    rw [toss_add, odd, toss_add, toss_add, toss_mul, sq, toss_const, sum_insert hj]
    have h0 : 0 ≤ ∑ i ∈ s, y i ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    change toss (fun ε => R ε ^ 4) ≤ _ at ih
    nlinarith [sq_nonneg (y j ^ 2)]

variable {Ω : Type*} [Fintype Ω] [Nonempty Ω]

lemma lot_cauchy {f g : Ω → ℝ} : (lot fun o => f o * g o) ^ 2 ≤ (lot fun o => f o ^ 2) * lot fun o => g o ^ 2 := by
  have h1 : ∀ τ : ℝ, 0 ≤ (lot fun o => f o ^ 2) * (τ * τ) + (-(2 * lot fun o => f o * g o)) * τ + lot fun o => g o ^ 2 := fun τ => by
    have h2 : 0 ≤ lot fun o => (τ * f o - g o) ^ 2 := lot_nonneg fun _ => sq_nonneg _
    have e : ∀ o, (τ * f o - g o) ^ 2 = (τ ^ 2 * f o ^ 2 + (-(2 * τ)) * (f o * g o)) + g o ^ 2 := fun o => by ring
    simp only [e] at h2
    rw [lot_add, lot_add, lot_mul, lot_mul] at h2; linarith
  have h3 := discrim_le_zero h1
  rw [discrim] at h3; nlinarith

/-- **What is told through a chance that hangs on the lots.** `X` is what is looked for, `y + Σ U²` the chance it is seen through. Where fourth powers are held by `J`, only `J` times the mean of the second part counts, and `y` counts once. -/
lemma lot_seen {ι : Type*} [Fintype ι] {X : Ω → ℝ} {U : ι → Ω → ℝ} {y J : ℝ} (hy : 0 < y) (hJ : 0 ≤ J)
    (hX : (lot fun o => X o ^ 4) ≤ J * (lot fun o => X o ^ 2) ^ 2) (hU : ∀ i, (lot fun o => U i o ^ 4) ≤ J * (lot fun o => U i o ^ 2) ^ 2) :
    (lot fun o => X o ^ 2) / (y + J * ∑ i, lot fun o => U i o ^ 2) ≤ lot fun o => X o ^ 2 / (y + ∑ i, U i o ^ 2) := by
  set p := lot fun o => X o ^ 2 with hp
  have p0 : 0 ≤ p := lot_nonneg fun _ => sq_nonneg _
  set v := ∑ i, lot fun o => U i o ^ 2 with hv
  have v0 : 0 ≤ v := sum_nonneg fun _ _ => lot_nonneg fun _ => sq_nonneg _
  have cross : (lot fun o => X o ^ 2 * ∑ i, U i o ^ 2) ≤ J * p * v := by
    have e : (lot fun o => X o ^ 2 * ∑ i, U i o ^ 2) = ∑ i, lot fun o => X o ^ 2 * U i o ^ 2 := by rw [← lot_sum]; simp only [mul_sum]
    rw [e, hv, mul_sum]
    refine sum_le_sum fun i _ => ?_
    have u0 : 0 ≤ lot fun o => U i o ^ 2 := lot_nonneg fun _ => sq_nonneg _
    refine le_of_sq_le_sq (lot_cauchy.trans ?_) (by positivity)
    have e4 : ∀ x : ℝ, (x ^ 2) ^ 2 = x ^ 4 := fun x => by ring
    simp only [e4]
    refine (mul_le_mul hX (hU i) (lot_nonneg fun _ => by positivity) (by positivity)).trans (le_of_eq (by ring))
  set B := y + J * v with hB
  have B0 : 0 < B := by positivity
  have pt : ∀ o, 2 * B⁻¹ * X o ^ 2 + (-(B⁻¹ ^ 2)) * (y * X o ^ 2 + X o ^ 2 * ∑ i, U i o ^ 2) ≤ X o ^ 2 / (y + ∑ i, U i o ^ 2) := fun o => by
    set S := y + ∑ i, U i o ^ 2 with hS
    have S0 : 0 < S := by have : 0 ≤ ∑ i, U i o ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
                          positivity
    rw [le_div_iff₀ S0]
    have : X o ^ 2 - (2 * B⁻¹ * X o ^ 2 + -B⁻¹ ^ 2 * (y * X o ^ 2 + X o ^ 2 * ∑ i, U i o ^ 2)) * S = X o ^ 2 * (1 - B⁻¹ * S) ^ 2 := by rw [hS]; ring
    nlinarith [mul_nonneg (sq_nonneg (X o)) (sq_nonneg (1 - B⁻¹ * S))]
  refine le_trans ?_ (lot_le pt)
  rw [lot_add, lot_mul, lot_mul, lot_add, lot_mul, ← hp]
  have h1 := mul_le_mul_of_nonneg_left cross (sq_nonneg B⁻¹)
  have e : p / B = 2 * B⁻¹ * p - B⁻¹ ^ 2 * (y * p + J * p * v) := by rw [hB]; field_simp; ring
  rw [e]; linarith
end Fourth

section Upper
variable {k O L : Type*} [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L]

/-- Kicks with no rare great ones: the fourth power is held by the square of the second, `J` times. 3 for signs and for a normal chance; at most `4 · (how many kicks)` always (`mild_any`). -/
def Mild (D : Body k O) (J : ℝ) : Prop := 3 ≤ J ∧ ∀ (a : ℝ) (x : k → ℝ), (lot fun o => (a + x ⬝ᵥ D.κ o) ^ 4) ≤ J * (a ^ 2 + x ⬝ᵥ D.W *ᵥ x) ^ 2

lemma lin_mean (D : Body k O) (x : k → ℝ) : (lot fun o => x ⬝ᵥ D.κ o) = 0 := by rw [lot, ← mul_sum, ← dotProduct_sum, D.even]; simp

/-- Always: 4 times the number of kicks. -/
theorem mild_any (D : Body k O) : Mild D (4 * Fintype.card O) := by
  have n1 : (1 : ℝ) ≤ Fintype.card O := by exact_mod_cast Fintype.card_pos
  refine ⟨by linarith, fun a x => ?_⟩
  set n := (Fintype.card O : ℝ) with hn
  set q := x ⬝ᵥ D.W *ᵥ x with hq
  have eq : q = lot fun o => (x ⬝ᵥ D.κ o) ^ 2 := D.W_form x
  have q0 : 0 ≤ q := eq ▸ lot_nonneg fun _ => sq_nonneg _
  have h4 : (lot fun o => (x ⬝ᵥ D.κ o) ^ 4) ≤ n * q ^ 2 := by
    have h1 : ∀ o, (x ⬝ᵥ D.κ o) ^ 2 ≤ n * q := fun o => by
      rw [eq, lot, mul_sum]
      refine le_trans (le_of_eq ?_) (single_le_sum (f := fun o => n * (1 / (Fintype.card O : ℝ) * (x ⬝ᵥ D.κ o) ^ 2)) (fun _ _ => by positivity) (mem_univ o))
      rw [← hn]; field_simp
    have h2 : (lot fun o => (x ⬝ᵥ D.κ o) ^ 4) ≤ lot fun o => (n * q) * (x ⬝ᵥ D.κ o) ^ 2 := lot_le fun o => by
      have := mul_le_mul_of_nonneg_right (h1 o) (sq_nonneg (x ⬝ᵥ D.κ o)); nlinarith
    rw [lot_mul, ← eq] at h2; linarith
  have pt : ∀ o, (a + x ⬝ᵥ D.κ o) ^ 4 ≤ (a ^ 4 + (8 * a ^ 2) * (x ⬝ᵥ D.κ o) ^ 2) + (4 * a ^ 3) * (x ⬝ᵥ D.κ o) + 3 * (x ⬝ᵥ D.κ o) ^ 4 := fun o => by
    set t := x ⬝ᵥ D.κ o
    nlinarith [mul_nonneg (sq_nonneg t) (sq_nonneg (a - t))]
  refine (lot_le pt).trans ?_
  rw [lot_add, lot_add, lot_add, lot_const, lot_mul, lot_mul, lot_mul, lin_mean, ← eq]
  nlinarith [mul_nonneg (sq_nonneg a) q0, mul_nonneg (sub_nonneg.2 n1) (mul_nonneg (sq_nonneg a) q0), mul_nonneg (sub_nonneg.2 n1) (sq_nonneg (a ^ 2)), mul_nonneg (sub_nonneg.2 n1) (sq_nonneg q), sq_nonneg (a ^ 2)]

variable {D : Body k O} {J : ℝ}

/-- The lots and the kicks as one lot. -/
lemma lot_pair {A B : Type*} [Fintype A] [Fintype B] (f : A → B → ℝ) : (lot fun a => lot fun b => f a b) = lot fun p : A × B => f p.1 p.2 := by
  simp only [lot, Fintype.sum_prod_type, mul_sum, Fintype.card_prod]
  refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
  push_cast; rw [← mul_assoc]; congr 1; simp only [one_div, mul_inv]

lemma toss_lot (f : (k → Bool) → O → ℝ) : (toss fun ε => lot fun o => f ε o) = lot fun p : (k → Bool) × O => f p.1 p.2 := by rw [← lot_is_toss, lot_pair]

/-- The mean square of where the coins come down, along `x`. -/
noncomputable def far2 (D : Body k O) (h : St k) (x : k → ℝ) : ℝ := (x ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) + x ⬝ᵥ D.W *ᵥ x

lemma W_nn (x : k → ℝ) : 0 ≤ x ⬝ᵥ D.W *ᵥ x := by rw [W_form]; exact lot_nonneg fun _ => sq_nonneg _

lemma far2_nn (h x) : 0 ≤ far2 D h x := add_nonneg (add_nonneg (sq_nonneg _) (form_nonneg (spr_pos h) _)) (W_nn x)

lemma far2_eq (h : St k) (t : ℕ) (x : k → ℝ) : (lot fun p : (k → Bool) × O => ((D.coin t h p.1 + D.κ p.2) ⬝ᵥ x) ^ 2) = far2 D h x := by
  rw [← toss_lot (fun ε o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2), Body.told]; rfl

lemma far4 (hJ : Mild D J) (h : St k) (t : ℕ) (x : k → ℝ) : (lot fun p : (k → Bool) × O => ((D.coin t h p.1 + D.κ p.2) ⬝ᵥ x) ^ 4) ≤ J * far2 D h x ^ 2 := by
  set y : k → ℝ := (D.E *ᵥ x) ᵥ* h.2.1 with hy
  set s := ∑ j, y j ^ 2 with hs
  have es : s = (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) := by
    rw [hs, spr, ← mulVec_mulVec, dotProduct_mulVec, mulVec_transpose]; exact sum_congr rfl fun j _ => sq _
  have s0 : 0 ≤ s := sum_nonneg fun _ _ => sq_nonneg _
  have e : ∀ ε o, (D.coin t h ε + D.κ o) ⬝ᵥ x = (x ⬝ᵥ D.E *ᵥ h.1 + x ⬝ᵥ D.κ o) + ∑ j, y j * sgn (ε j) := fun ε o => by
    have h1 : ∑ j, y j * sgn (ε j) = (D.E *ᵥ x) ⬝ᵥ h.2.1 *ᵥ fun j => sgn (ε j) := by rw [dotProduct_mulVec]; rfl
    rw [h1, dotProduct_comm, dotProduct_add, coin, mulVec_add, dotProduct_add, dotProduct_mulVec x D.E (h.2.1 *ᵥ _), ← mulVec_transpose, E_symm]; ring
  rw [← lot_pair (fun ε o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 4)]
  have sw : (lot fun ε : k → Bool => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 4) = lot fun o => toss fun ε => ((x ⬝ᵥ D.E *ᵥ h.1 + x ⬝ᵥ D.κ o) + ∑ j, y j * sgn (ε j)) ^ 4 := by
    simp only [e, ← lot_is_toss]
    simp only [lot, mul_sum]; rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [sw]
  set a := x ⬝ᵥ D.E *ᵥ h.1 with ha
  set q := x ⬝ᵥ D.W *ᵥ x with hq
  have q0 : 0 ≤ q := W_nn x
  have one : ∀ o, (toss fun ε => ((a + x ⬝ᵥ D.κ o) + ∑ j, y j * sgn (ε j)) ^ 4) ≤ (a + x ⬝ᵥ D.κ o) ^ 4 + ((6 * s) * (a + x ⬝ᵥ D.κ o) ^ 2 + 3 * s ^ 2) := fun o => by
    -- the fixed part counts once, not 3 times
    set b := a + x ⬝ᵥ D.κ o
    have o1 : toss (fun ε => ∑ j, y j * sgn (ε j)) = 0 := by have := toss_line 0 y; simpa using this
    have o3 : toss (fun ε => (∑ j, y j * sgn (ε j)) ^ 3) = 0 := by
      have h1 : ∀ f : (k → Bool) → ℝ, toss f = toss fun ε => f fun j => !ε j := fun f => by
        simp only [toss]
        exact sum_nbij' (fun ε j => !ε j) (fun ε j => !ε j) (fun _ _ => mem_univ _) (fun _ _ => mem_univ _) (fun _ _ => by simp) (fun _ _ => by simp) (fun _ _ => by simp)
      have h2 := h1 fun ε => (∑ j, y j * sgn (ε j)) ^ 3
      have h3 : ∀ ε : k → Bool, (∑ j, y j * sgn (!ε j)) ^ 3 = (-1) * (∑ j, y j * sgn (ε j)) ^ 3 := fun ε => by
        simp only [sgn_not, mul_neg, sum_neg_distrib]; ring
      simp only [h3] at h2; rw [toss_mul] at h2; linarith
    have o2 : toss (fun ε => (∑ j, y j * sgn (ε j)) ^ 2) = s := by have := toss_sq 0 y; simpa using this
    have o4 : toss (fun ε => (∑ j, y j * sgn (ε j)) ^ 4) ≤ 3 * s ^ 2 := by have := toss_four y 0 univ; simpa using this
    have e4 : ∀ ε : k → Bool, (b + ∑ j, y j * sgn (ε j)) ^ 4 = (((b ^ 4 + (4 * b ^ 3) * ∑ j, y j * sgn (ε j)) + (6 * b ^ 2) * (∑ j, y j * sgn (ε j)) ^ 2) + (4 * b) * (∑ j, y j * sgn (ε j)) ^ 3) + (∑ j, y j * sgn (ε j)) ^ 4 := fun ε => by ring
    simp only [e4]
    rw [toss_add, toss_add, toss_add, toss_add, toss_const, toss_mul, toss_mul, toss_mul, o1, o2, o3]
    linarith
  refine (lot_le one).trans ?_
  have m2 : (lot fun o => (a + x ⬝ᵥ D.κ o) ^ 2) = a ^ 2 + q := by
    have e2 : ∀ o, (a + x ⬝ᵥ D.κ o) ^ 2 = (a ^ 2 + (2 * a) * (x ⬝ᵥ D.κ o)) + (x ⬝ᵥ D.κ o) ^ 2 := fun o => by ring
    simp only [e2]; rw [lot_add, lot_add, lot_const, lot_mul, lin_mean, ← W_form]; ring
  rw [lot_add, lot_add, lot_mul, lot_const, m2]
  have h1 := hJ.2 a x
  have h2 := hJ.1
  have e5 : far2 D h x = (a ^ 2 + q) + s := by rw [far2, es]; ring
  rw [e5]
  have p0 : 0 ≤ a ^ 2 + q := by positivity
  nlinarith [mul_nonneg p0 s0, mul_nonneg (sub_nonneg.2 h2) (mul_nonneg p0 s0), mul_nonneg (sub_nonneg.2 h2) (sq_nonneg s)]

/-! ### One act of the coins, the chance in the pay counted as it is now -/

/-- How far the best place lies out in the world `w`, and the kicks: `w · E w + tr (Q W)`, a pay. -/
noncomputable def size (D : Body k O) (w : k → ℝ) : ℝ := w ⬝ᵥ D.E *ᵥ w + (D.Q * D.W).trace

/-- Its mean under the belief. -/
noncomputable def sizes (D : Body k O) (h : St k) : ℝ := h.1 ⬝ᵥ D.E *ᵥ h.1 + (D.E * spr h).trace + (D.Q * D.W).trace

/-- The doubt in the pay itself, in the mean over the coins and the kicks. -/
noncomputable def dim (D : Body k O) (h : St k) : ℝ := ∑ j, far2 D h (h.2.1ᵀ j)

variable {H : Matrix k k ℝ}

lemma QW_eq (h1 : D.Q = Hᵀ * H) : (D.Q * D.W).trace = ∑ i, H i ⬝ᵥ D.W *ᵥ H i := by rw [h1, tr_form]

lemma QW_nn : 0 ≤ (D.Q * D.W).trace := by
  obtain ⟨H, h1, _⟩ := D.roots
  rw [QW_eq h1]; exact sum_nonneg fun i _ => W_nn _

lemma row_E (H : Matrix k k ℝ) (i : k) : D.E *ᵥ H i = (H * D.E) i := by
  conv_lhs => rw [← D.E_symm]
  rw [mulVec_transpose]; rfl

lemma E_sq (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (x : k → ℝ) : x ⬝ᵥ D.E *ᵥ x = ∑ i, ((H * D.E) i ⬝ᵥ x) ^ 2 := by
  conv_lhs => rw [h2]
  exact root_form _ _

lemma sizes_eq (h1 : D.Q = Hᵀ * H) (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (h : St k) : sizes D h = ∑ i, far2 D h (H i) := by
  have e : (D.E * spr h).trace = ∑ i, (H * D.E) i ⬝ᵥ spr h *ᵥ (H * D.E) i := by rw [← tr_form, ← h2]
  simp only [far2, sum_add_distrib]
  rw [sizes, QW_eq h1, e, E_sq h2]
  congr 2
  · refine sum_congr rfl fun i _ => ?_
    rw [← D.row_mul]; rfl
  · exact sum_congr rfl fun i _ => by rw [row_E]

lemma sizes_nn (h : St k) : 0 ≤ sizes D h := by
  obtain ⟨H, h1, h2⟩ := D.roots
  rw [sizes_eq h1 h2]; exact sum_nonneg fun i _ => far2_nn _ _

lemma size_nn (w : k → ℝ) : 0 ≤ size D w := add_nonneg (form_nonneg D.E_pos _) QW_nn

lemma size_mean (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (size D w) = ENNReal.ofReal (sizes D h) := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have e : ∀ w, size D w = (D.Q * D.W).trace + 1 * ∑ i, ((H * D.E) i ⬝ᵥ w - 0) ^ 2 := fun w => by rw [size, E_sq h2]; simp only [sub_zero]; ring
  simp only [e]
  refine (mean_sq h (fun i => (H * D.E) i) (fun _ => 0) zero_le_one QW_nn).trans ?_
  have e3 : (D.E * spr h).trace = ∑ i, (H * D.E) i ⬝ᵥ spr h *ᵥ (H * D.E) i := by rw [← tr_form, ← h2]
  rw [sizes, e3, E_sq h2, sum_add_distrib]; simp only [sub_zero]; congr 1; ring

lemma seen_as (h : St k) (z : k → ℝ) : z ⬝ᵥ spr h *ᵥ z = ∑ j, (z ⬝ᵥ h.2.1ᵀ j) ^ 2 := by
  have e : spr h = (h.2.1ᵀ)ᵀ * h.2.1ᵀ := by rw [transpose_transpose]; rfl
  rw [e, root_form]; exact sum_congr rfl fun j _ => by rw [dotProduct_comm]

lemma dim_nn (h : St k) : 0 ≤ dim D h := sum_nonneg fun _ _ => far2_nn _ _

/-- What an act tells along `x`, the chance in the pay raised only by `J` times the doubt there is. -/
lemma tells_row (hJ : Mild D J) (h : St k) (t : ℕ) (x : k → ℝ) :
    far2 D h x / (D.Y ^ 2 + J * dim D h) ≤ toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) := by
  rw [toss_lot (fun ε o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))]
  have h1 := lot_seen (Ω := (k → Bool) × O) (X := fun p => (D.coin t h p.1 + D.κ p.2) ⬝ᵥ x) (U := fun j p => (D.coin t h p.1 + D.κ p.2) ⬝ᵥ h.2.1ᵀ j) (y := D.Y ^ 2) (J := J) D.v_pos (by linarith [hJ.1])
    (by rw [far2_eq]; exact far4 hJ h t x) (fun j => by rw [far2_eq]; exact far4 hJ h t _)
  simp only [far2_eq] at h1
  simp only [seen_as]
  exact h1

/-- What is unknown and matters is no more than the root of the doubt in the pay. -/
lemma dim_low [Nonempty k] (h : St k) : (D.E * spr h).trace ^ 2 ≤ Fintype.card k * dim D h := by
  have e : (D.E * spr h).trace = ∑ j, h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.2.1ᵀ j := by
    have e1 : spr h = (h.2.1ᵀ)ᵀ * h.2.1ᵀ := by rw [transpose_transpose]; rfl
    rw [trace_mul_comm, e1, tr_form]
  rw [e]
  have cs := sum_mul_sq_le_sq_mul_sq univ (fun _ : k => (1 : ℝ)) (fun j => h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.2.1ᵀ j)
  simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at cs
  refine cs.trans ?_
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => ?_) (Nat.cast_nonneg _)
  have h1 : (h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.2.1ᵀ j) ^ 2 ≤ (D.E *ᵥ h.2.1ᵀ j) ⬝ᵥ spr h *ᵥ (D.E *ᵥ h.2.1ᵀ j) := by
    rw [seen_as, dotProduct_comm]
    exact single_le_sum (f := fun l => ((D.E *ᵥ h.2.1ᵀ j) ⬝ᵥ h.2.1ᵀ l) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
  have h2 := sq_nonneg (h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.1)
  have h3 := W_nn (D := D) (h.2.1ᵀ j)
  rw [far2]; linarith

/-- Doubt in the pay is told of, and what is told of is what matters. -/
lemma dim_told (h1 : D.Q = Hᵀ * H) (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (h : St k) : dim D h ^ 2 ≤ sizes D h * ∑ i, far2 D h (spr h *ᵥ (H * D.E) i) := by
  set U := ∑ i, far2 D h (spr h *ᵥ (H * D.E) i) with hU
  have key : ∀ τ : ℝ, 0 ≤ sizes D h * (τ * τ) + (-(2 * dim D h)) * τ + U := fun τ => by
    have pt : ∀ p : (k → Bool) × O, (2 * τ) * ∑ j, ((D.coin 0 h p.1 + D.κ p.2) ⬝ᵥ h.2.1ᵀ j) ^ 2 ≤ τ ^ 2 * (∑ i, ((D.coin 0 h p.1 + D.κ p.2) ⬝ᵥ H i) ^ 2) + ∑ i, ((D.coin 0 h p.1 + D.κ p.2) ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 := fun p => by
      set z := D.coin 0 h p.1 + D.κ p.2 with hz
      have h3 := upto D.E_pos (τ • z) (spr h *ᵥ z)
      have e1 : D.E⁻¹ = D.Q := by rw [Body.E, nonsing_inv_nonsing_inv _ D.hQ.det_pos.ne'.isUnit]
      rw [e1, h1, root_form, E_sq h2, smul_dotProduct, smul_eq_mul, seen_as] at h3
      have e2 : ∑ i, (H i ⬝ᵥ τ • z) ^ 2 = τ ^ 2 * ∑ i, (z ⬝ᵥ H i) ^ 2 := by
        rw [mul_sum]; exact sum_congr rfl fun i _ => by rw [dotProduct_smul, smul_eq_mul, dotProduct_comm (H i)]; ring
      have e3 : ∑ i, ((H * D.E) i ⬝ᵥ spr h *ᵥ z) ^ 2 = ∑ i, (z ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 := sum_congr rfl fun i _ => by rw [symm_form (spr_pos h)]
      rw [e2, e3] at h3; linarith
    have h4 := lot_le pt
    rw [lot_mul, lot_add, lot_mul, lot_sum, lot_sum, lot_sum] at h4
    simp only [far2_eq] at h4
    rw [← sizes_eq h1 h2, ← hU] at h4
    change 2 * τ * dim D h ≤ _ at h4; linarith
  have h5 := discrim_le_zero key
  rw [discrim] at h5; nlinarith

/-- **Where the doubt in the pay is great**, what matters is told of fast. -/
lemma act_rough [Nonempty k] (hJ : Mild D J) (h1 : D.Q = Hᵀ * H) (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (h : St k) (t : ℕ) {T θ : ℝ} (hT : 0 < T) (hθ : 0 < θ) (big : θ * D.Y ^ 2 ≤ J * dim D h) :
    3 / 2 * (D.E * spr h).trace - T / 2 * ∑ i, (toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))
      ≤ 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h / T := by
  have hv := D.v_pos
  have J0 : 0 < J := by linarith [hJ.1]
  have d0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set d := (Fintype.card k : ℝ) with hd
  set c := (D.E * spr h).trace with hc
  set V := dim D h with hV
  set Γ := sizes D h with hΓ
  set U := ∑ i, far2 D h (spr h *ᵥ (H * D.E) i) with hU
  have V0 : 0 < V := by
    have : 0 < J * V := lt_of_lt_of_le (by positivity) big
    exact (mul_pos_iff_of_pos_left J0).1 this
  have a1 : c ^ 2 ≤ d * V := dim_low h
  have a2 : V ^ 2 ≤ Γ * U := dim_told h1 h2 h
  have U0 : 0 ≤ U := sum_nonneg fun _ _ => far2_nn _ _
  have Γ0 : 0 < Γ := by
    rcases (sizes_nn (D := D) h).eq_or_lt with h0 | h0
    · rw [← hΓ] at h0; rw [← h0, zero_mul] at a2; exact absurd a2 (not_le.2 (by positivity))
    · exact h0
  have a3 : U / (D.Y ^ 2 + J * V) ≤ ∑ i, (toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := by
    rw [hU, sum_div]; exact sum_le_sum fun i _ => tells_row hJ h t _
  set a := θ / (d * Γ * J * (1 + θ)) with ha
  have a0 : 0 < a := by positivity
  have a4 : a * c ^ 2 ≤ U / (D.Y ^ 2 + J * V) := by
    rw [le_div_iff₀ (by positivity)]
    have b1 : a * c ^ 2 ≤ a * (d * V) := mul_le_mul_of_nonneg_left a1 a0.le
    have b2 : D.Y ^ 2 + J * V ≤ J * V * ((1 + θ) / θ) := by
      have : J * V * ((1 + θ) / θ) = J * V / θ + J * V := by field_simp
      rw [this]; have : D.Y ^ 2 ≤ J * V / θ := by rw [le_div_iff₀ hθ]; linarith
      linarith
    calc a * c ^ 2 * (D.Y ^ 2 + J * V) ≤ a * (d * V) * (J * V * ((1 + θ) / θ)) := mul_le_mul b1 b2 (by positivity) (by positivity)
      _ = V ^ 2 / Γ := by rw [ha]; field_simp
      _ ≤ U := by rw [div_le_iff₀ Γ0]; linarith
  have a5 : 3 / 2 * c - T / 2 * (a * c ^ 2) ≤ 9 / 8 / (a * T) := by
    rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (a * T * c - 3 / 2)]
  have a6 : 9 / 8 / (a * T) = 9 / 8 * (1 + 1 / θ) * d * J * Γ / T := by rw [ha]; field_simp; ring
  have a7 := mul_le_mul_of_nonneg_left (a4.trans a3) (by positivity : 0 ≤ T / 2)
  rw [← a6]; linarith

/-- **Where it is small**, one row: only `1 + θ` on the chance. -/
lemma row_small (hJ : Mild D J) (h : St k) (t : ℕ) {T θ : ℝ} (hT : 0 < T) (hθ : 0 < θ) (small : J * dim D h ≤ θ * D.Y ^ 2) (e : k → ℝ) :
    3 / 2 * (e ⬝ᵥ spr h *ᵥ e) - T / 2 * toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ e) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))
      ≤ 2 * (e ⬝ᵥ spr h *ᵥ e) - (4 * ((1 + θ) * D.Y ^ 2))⁻¹ * (T * far2 D h (spr h *ᵥ e) + √(8 * T) * D.Y * ((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ (spr h *ᵥ e))) := by
  have hv := D.v_pos
  have hY := D.hY
  have J0 : 0 < J := by linarith [hJ.1]
  set x := spr h *ᵥ e with hx
  set N := far2 D h x with hN
  set R := (1 + θ) * D.Y ^ 2 with hR
  have R0 : 0 < R := by positivity
  have N0 : 0 ≤ N := far2_nn _ _
  have V0 := dim_nn (D := D) h
  have h1 : R⁻¹ * N ≤ toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := by
    refine le_trans ?_ (tells_row hJ h t x)
    rw [inv_mul_eq_div]
    exact div_le_div_of_nonneg_left N0 (by positivity) (by rw [hR]; linarith)
  set q := x ⬝ᵥ D.E *ᵥ x with hq
  have q0 : 0 ≤ q := form_nonneg D.E_pos x
  set A := (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) with hA
  have hAN : A ≤ N := by
    have := W_nn (D := D) x
    have := sq_nonneg (x ⬝ᵥ D.E *ᵥ h.1); rw [hN, far2]; linarith
  set μ := √(2 * R / T) with hμ
  have μ2 : μ ^ 2 = 2 * R / T := Real.sq_sqrt (by positivity)
  have h2 : 2 * μ * q - μ ^ 2 * (e ⬝ᵥ x) ≤ A := by
    have h3 := form_nonneg (spr_pos h) (D.E *ᵥ x - μ • e)
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, ← hA, ← hx, symm_form (spr_pos h) (D.E *ᵥ x) e, ← hx, dotProduct_comm (D.E *ᵥ x) x, ← hq] at h3
    simp only [smul_eq_mul] at h3
    linarith
  have h3 : √(8 * T) * D.Y ≤ 2 * T * μ := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (by positivity), mul_pow, μ2]
    have : (2 * T) ^ 2 * (2 * R / T) = 8 * T * R := by field_simp; ring
    rw [this]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [hR]; nlinarith
  have h4 : √(8 * T) * D.Y * q ≤ 2 * T * μ * q := mul_le_mul_of_nonneg_right h3 q0
  have h5 : T * (μ ^ 2 * (e ⬝ᵥ x)) = 2 * R * (e ⬝ᵥ x) := by rw [μ2]; field_simp
  have h6 : T * N + √(8 * T) * D.Y * q ≤ 2 * T * N + 2 * R * (e ⬝ᵥ x) := by nlinarith [mul_le_mul_of_nonneg_left h2 hT.le, mul_le_mul_of_nonneg_left hAN hT.le]
  have h7 : (4 * R)⁻¹ * (T * N + √(8 * T) * D.Y * q) ≤ T / 2 * (R⁻¹ * N) + 1 / 2 * (e ⬝ᵥ x) := by
    calc _ ≤ (4 * R)⁻¹ * (2 * T * N + 2 * R * (e ⬝ᵥ x)) := mul_le_mul_of_nonneg_left h6 (by positivity)
      _ = _ := by field_simp; ring
  have h8 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ T / 2)
  linarith

/-- One row against the worlds, the factor being a number. -/
lemma row_worlds (h : St k) {T R : ℝ} (hT : 0 < T) (hR : 0 < R) (e : k → ℝ) :
    ENNReal.ofReal (2 * (e ⬝ᵥ spr h *ᵥ e) - R⁻¹ * (T * far2 D h (spr h *ᵥ e) + √(8 * T) * D.Y * ((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ (spr h *ᵥ e))))
      ≤ ∫⁻ w, bel h w * ENNReal.ofReal (R * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) := by
  have hY := D.hY
  set x := spr h *ᵥ e with hx
  have ex : 0 ≤ e ⬝ᵥ x := form_nonneg (spr_pos h) e
  have W0 := W_nn (D := D) x
  have q0 : 0 ≤ x ⬝ᵥ D.E *ᵥ x := form_nonneg D.E_pos x
  have flip : ∀ w : k → ℝ, x ⬝ᵥ D.E *ᵥ w = (D.E *ᵥ x) ⬝ᵥ w := fun w => by rw [dotProduct_mulVec, ← mulVec_transpose, E_symm]
  have m1 : ∫⁻ w, bel h w * ENNReal.ofReal (R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x)) = ENNReal.ofReal (R⁻¹ * (T * far2 D h x + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x))) := by
    have e1 : ∀ w, R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x) = R⁻¹ * (T * (x ⬝ᵥ D.W *ᵥ x) + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x)) + R⁻¹ * T * ∑ _i : Unit, ((D.E *ᵥ x) ⬝ᵥ w - 0) ^ 2 := fun w => by
      rw [seen_form, flip w]; simp only [univ_unique, sum_singleton, sub_zero]; ring
    simp only [e1]
    refine (mean_sq h (fun _ : Unit => D.E *ᵥ x) (fun _ => 0) (by positivity) (by positivity)).trans ?_
    congr 1; rw [far2, flip h.1]; simp only [univ_unique, sum_singleton, sub_zero]; ring
  have pt : ∀ w, ENNReal.ofReal (2 * (e ⬝ᵥ x)) * bel h w ≤ bel h w * ENNReal.ofReal (R * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) + bel h w * ENNReal.ofReal (R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x)) := fun w => by
    have h1 := upto_mul (D.seen_pos hT w) e x (inv_pos.2 hR)
    rw [inv_inv] at h1
    rw [← mul_add, mul_comm, ← ENNReal.ofReal_add (mul_nonneg hR.le (form_nonneg (D.seen_pos hT w).inv e)) (mul_nonneg (by positivity) (form_nonneg (D.seen_pos hT w) x))]
    exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (by linarith)) _
  have ms : Measurable fun w => bel h w * ENNReal.ofReal (R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x)) := by
    have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
    simp only [seen_form]
    exact (bel_meas h).mul (((((((meas_dot measurable_const h1).pow_const 2).add_const _).const_mul _).add_const _).const_mul _).ennreal_ofReal)
  have key := lintegral_mono (μ := volume) pt
  rw [lintegral_const_mul _ (bel_meas h), bel_one, mul_one, lintegral_add_right _ ms, m1] at key
  have N0 := far2_nn (D := D) h x
  exact ofReal_sub_le (by positivity) key

/-- **What act `T` may lose in the world `w`**, the doubt in the pay counted as it falls: the chance `Y²` raised by `1 + θ`, and a log's share of a pay as large as the places are. -/
noncomputable def owes (D : Body k O) (θ J T : ℝ) (w : k → ℝ) : ℝ := 4 * ((1 + θ) * D.Y ^ 2) * (D.E * (D.seen T w)⁻¹).trace + 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * size D w / T

lemma size_meas : Measurable (size D) := (meas_dot measurable_id (meas_mulVec measurable_const measurable_id)).add_const _

lemma tell_meas (T : ℝ) : Measurable fun w => (D.E * (D.seen T w)⁻¹).trace := by
  obtain ⟨G, hG⟩ := D.rows
  simp only [hG]
  exact Finset.measurable_sum _ fun i _ => meas_dot measurable_const (meas_mulVec (meas_inv (seen_meas T)) measurable_const)

lemma owes_meas (θ J T : ℝ) : Measurable fun w => ENNReal.ofReal (owes D θ J T w) :=
  (((tell_meas T).const_mul _).add ((size_meas.const_mul _).div_const _)).ennreal_ofReal

/-- **One act of the coins**, against what was unknown and what the worlds may lose. -/
lemma act2 [Nonempty k] (hJ : Mild D J) {θ : ℝ} (hθ : 0 < θ) (h : St k) (t : ℕ) :
    ENNReal.ofReal (toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2) ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ENNReal.ofReal (owes D θ J (t + 1) w) := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have hY := D.hY
  have J0 : 0 < J := by linarith [hJ.1]
  set G : k → k → ℝ := fun i => (H * D.E) i with hG'
  have hG : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, G i ⬝ᵥ C *ᵥ G i := fun C => by rw [← tr_form, ← h2]
  have hT : (0 : ℝ) < t + 1 := by positivity
  set F : k → ℝ := fun i => toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) with hF
  have e1 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) = (D.E * spr h).trace / 2 + (t + 1) / 2 * ((D.E * spr h).trace - ∑ i, F i) := by
    have h1 : ∀ ε, D.score (t + 1) h (D.coin t h ε) = D.short h.1 (D.coin t h ε) + (t + 1) / 2 * ((D.E * spr h).trace + (-1) * ∑ i, lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := fun ε => by
      rw [score, ← lot_sum]
      congr 2
      rw [show (lot fun o => (D.E * Belief.stepP (D.Y ^ 2) (D.coin t h ε + D.κ o) (spr h)).trace) = lot fun o => (D.E * spr h).trace + (-1) * ∑ i, ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) from by congr 1; funext o; rw [tr_step hG]; ring]
      rw [lot_add, lot_const, lot_mul]
    simp only [h1]
    rw [toss_add, coin_cost, toss_mul, toss_add, toss_const, toss_mul, toss_sum]; ring
  have c0 := tr_nn (D := D) h
  have s0 : ∀ w, 0 ≤ 4 * ((1 + θ) * D.Y ^ 2) * (D.E * (D.seen (t + 1) w)⁻¹).trace := fun w => by
    rw [hG]; exact mul_nonneg (by positivity) (sum_nonneg fun i _ => form_nonneg (D.seen_pos hT w).inv _)
  have e0 : ∀ w, 0 ≤ 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * size D w / (t + 1) := fun w => by have := size_nn (D := D) w; positivity
  rcases le_total (J * dim D h) (θ * D.Y ^ 2) with hs | hs
  · have e2 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2 = t / 2 * (D.E * spr h).trace + ∑ i, (3 / 2 * (G i ⬝ᵥ spr h *ᵥ G i) - (t + 1) / 2 * F i) := by
      have h2 := hG (spr h)
      rw [e1, sum_sub_distrib, ← mul_sum, ← mul_sum, ← h2]; ring
    rw [e2]
    refine ENNReal.ofReal_add_le.trans (add_le_add le_rfl ?_)
    calc _ ≤ ∑ i, ENNReal.ofReal (3 / 2 * (G i ⬝ᵥ spr h *ᵥ G i) - (t + 1) / 2 * F i) := ofReal_sum_le _ _
      _ ≤ ∑ i, ∫⁻ w, bel h w * ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2) * (G i ⬝ᵥ (D.seen (t + 1) w)⁻¹ *ᵥ G i)) := sum_le_sum fun i _ => (ENNReal.ofReal_le_ofReal (row_small hJ h t hT hθ hs (G i))).trans (row_worlds h hT (by positivity) (G i))
      _ = ∫⁻ w, bel h w * ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2) * (D.E * (D.seen (t + 1) w)⁻¹).trace) := by
        have m : ∀ i, Measurable fun w => bel h w * ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2) * (G i ⬝ᵥ (D.seen (t + 1) w)⁻¹ *ᵥ G i)) := fun i => (bel_meas h).mul ((meas_dot measurable_const (meas_mulVec (meas_inv (seen_meas _)) measurable_const)).const_mul _).ennreal_ofReal
        rw [← lintegral_finsetSum _ fun i _ => m i]
        refine lintegral_congr fun w => ?_
        rw [hG, mul_sum, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (by positivity) (form_nonneg (D.seen_pos hT w).inv _), mul_sum]
      _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (le_add_of_nonneg_right (e0 w))) _
  · have e2 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2 = t / 2 * (D.E * spr h).trace + (3 / 2 * (D.E * spr h).trace - (t + 1) / 2 * ∑ i, F i) := by rw [e1]; ring
    rw [e2]
    refine ENNReal.ofReal_add_le.trans (add_le_add le_rfl ((ENNReal.ofReal_le_ofReal (act_rough hJ h1 h2 h t hT hθ hs)).trans ?_))
    set K := 9 / 8 * (1 + 1 / θ) * Fintype.card k * J / (t + 1) with hK
    have K0 : 0 ≤ K := by positivity
    have e3 : 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h / (t + 1) = K * sizes D h := by rw [hK]; ring
    rw [e3, ENNReal.ofReal_mul K0, ← size_mean, ← lintegral_const_mul _ (show Measurable fun w => bel h w * ENNReal.ofReal (size D w) from (bel_meas h).mul size_meas.ennreal_ofReal)]
    refine lintegral_mono fun w => ?_
    rw [mul_left_comm, ← ENNReal.ofReal_mul K0]
    refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
    rw [owes, show K * size D w = 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * size D w / (t + 1) by rw [hK]; ring]
    exact le_add_of_nonneg_left (s0 w)

variable {σ : ℕ → St k → L → k → ℝ}

/-- The potential of the file read, for any dues that are functions of the world. -/
theorem dues_any [Nonempty k] {R : ℕ → (k → ℝ) → ℝ≥0∞} (mR : ∀ t, Measurable (R t)) (one : ∀ (t : ℕ) h, ENNReal.ofReal (toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2) ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * R t w)
    (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (n) : ∀ t h, ∫⁻ w, bel h w * D.lost σ n t w h ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ∑ s ∈ range n, R (t + s) w := by
  induction n with
  | zero => intro t h; simp [lost]
  | succ n ih =>
    intro t h
    set S : (k → ℝ) → ℝ≥0∞ := fun w => ∑ s ∈ range n, R (t + 1 + s) w with hS
    have mS : Measurable S := Finset.measurable_sum _ fun s _ => mR _
    rw [lost_mean hσ]
    have step : ∀ l o, ∫⁻ y, ENNReal.ofReal (Belief.normal ((σ t h l + D.κ o) ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) (σ t h l + D.κ o)) y) * ∫⁻ w, bel (D.nx h (σ t h l + D.κ o) y) w * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y)
        ≤ ENNReal.ofReal ((t + 1) / 2 * (D.E * Belief.stepP (D.Y ^ 2) (σ t h l + D.κ o) (spr h)).trace) + ∫⁻ w, bel h w * S w := fun l o => by
      set z := σ t h l + D.κ o with hz
      have hs := Belief.spread_pos (φ := z) D.v_pos (spr_pos h)
      have mn : Measurable fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have one : ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) = 1 := by
        obtain ⟨h1, h2⟩ := Belief.normal_integral (z ⬝ᵥ h.1) hs
        rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normal_nonneg _ _ _), h2, ENNReal.ofReal_one]
      calc _ ≤ ∫⁻ y, (ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ENNReal.ofReal ((t + 1) / 2 * (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace) + ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * S w) := by
            refine lintegral_mono fun y => ?_
            rw [← mul_add]
            refine mul_le_mul_right ?_ _
            have h1 := ih (t + 1) (D.nx h z y)
            rw [nx_spr] at h1
            push_cast at h1 ⊢
            simpa [hS] using h1
        _ = _ := by rw [lintegral_add_left (mn.mul_const _), lintegral_mul_const _ mn, one, one_mul, stays mS]
    have e3 : ∀ w, bel h w * ∑ s ∈ range (n + 1), R (t + s) w = bel h w * R t w + bel h w * S w := fun w => by
      rw [sum_range_succ', add_comm, mul_add, hS, add_zero]
      congr 2; exact sum_congr rfl fun s _ => by rw [show t + (s + 1) = t + 1 + s by ring]
    simp only [e3]
    have md : Measurable fun w => bel h w * R t w := (bel_meas h).mul (mR t)
    rw [lintegral_add_left md, ← add_assoc]
    have t0 : ∀ z, 0 ≤ (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace := fun z => by rw [← D.nx_spr h z 0]; exact tr_nn _
    have sc : ∀ l, 0 ≤ D.score (t + 1) h (σ t h l) := fun l => add_nonneg (short_nn _ _) (mul_nonneg (by positivity) (lot_nonneg fun o => t0 _))
    calc _ ≤ mid fun l => ENNReal.ofReal (D.score (t + 1) h (σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * S w := by
          refine mid_mono fun l => ?_
          rw [short_mean]
          refine (add_le_add le_rfl (mid_mono (step l))).trans ?_
          rw [mid_add, mid_const, mid_lot fun o => mul_nonneg (by positivity) (t0 _), ← add_assoc, ← ENNReal.ofReal_add (add_nonneg (short_nn _ _) (by have := tr_nn (D := D) h; positivity)) (lot_nonneg fun o => mul_nonneg (by positivity) (t0 _)), lot_mul]
          refine le_of_eq ?_
          congr 2; rw [score]; ring
      _ = ENNReal.ofReal ((lot fun l => D.score (t + 1) h (σ t h l)) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * S w := by
          rw [mid_add, mid_const, mid_lot fun l => add_nonneg (sc l) (by have := tr_nn (D := D) h; positivity), lot_add, lot_const]
      _ ≤ _ := add_le_add ((ENNReal.ofReal_le_ofReal (add_le_add (hf t h) le_rfl)).trans (one t h)) le_rfl

/-- **The upper side with no `rough`**: `4 (1 + θ) Y²` in its place, for any `θ > 0`, and `9/8 (1 + 1/θ) d J` times a pay the size of the places for a log. Any mean in the prior. -/
theorem fair_tight [Nonempty k] (hJ : Mild D J) {θ : ℝ} (hθ : 0 < θ) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (h₀ : St k) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤ ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) := by
  have h1 := dues_any (R := fun t w => ENNReal.ofReal (owes D θ J (t + 1) w)) (fun t => owes_meas _ _ _) (fun t h => act2 hJ hθ h t) hσ hf N 0 h₀
  simpa using h1
end Upper

/-! ### Any agent, in the same body with normal chance -/

section Floor
variable {k O L R : Type*} [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L] [MeasurableSpace R] {D : Body k O}

lemma int_mul {X : Type*} [MeasurableSpace X] {μ : Measure X} (c : ℝ≥0∞) {f g : X → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) : ∫⁻ x, c * (f x * g x) ∂μ = c * ∫⁻ x, f x * g x ∂μ := lintegral_const_mul _ (hf.mul hg)
lemma int_add {X : Type*} [MeasurableSpace X] {μ : Measure X} {f g h : X → ℝ≥0∞} (hg : Measurable g) (hh : Measurable h) : ∫⁻ x, (f x + (g x + h x)) ∂μ = ∫⁻ x, f x ∂μ + (∫⁻ x, g x ∂μ + ∫⁻ x, h x ∂μ) := by
  rw [← lintegral_add_left hg]; exact lintegral_add_right _ (hg.add hh)

lemma int_add' {X : Type*} [MeasurableSpace X] {μ : Measure X} {f g h : X → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) : ∫⁻ x, (f x + g x + h x) ∂μ = ∫⁻ x, f x ∂μ + ∫⁻ x, g x ∂μ + ∫⁻ x, h x ∂μ := by
  rw [← lintegral_add_left hf]; exact lintegral_add_left (hf.add hg) _

/-- What an agent loses that keeps any record `R` at all and acts on it, by lots if it likes. `nx`: how the record goes on, from the place come to and the pay seen. -/
noncomputable def lostR (D : Body k O) (nx : R → (k → ℝ) → ℝ → R) (σ : ℕ → R → L → k → ℝ) : ℕ → ℕ → (k → ℝ) → R → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, t, w, r => mid fun l => ENNReal.ofReal (D.short w (σ t r l)) + mid fun o => ∫⁻ y, nrm D.Y ((σ t r l + D.κ o) ⬝ᵥ w) y * lostR D nx σ n (t + 1) w (nx r (σ t r l + D.κ o) y)

/-- The agents of the file read are of this kind, their record being the belief. -/
lemma lostR_own (σ : ℕ → St k → L → k → ℝ) (n) : ∀ t w h, lostR D D.nx σ n t w h = D.lost σ n t w h := by
  induction n with
  | zero => intro t w h; rfl
  | succ n ih => intro t w h; simp only [lostR, lost, go, ih]

/-- A record that the belief can be read off. -/
structure Keeps (D : Body k O) (nx : R → (k → ℝ) → ℝ → R) (b : R → St k) (σ : ℕ → R → L → k → ℝ) : Prop where
  mn : Measurable fun p : R × (k → ℝ) × ℝ => nx p.1 p.2.1 p.2.2
  ms : ∀ t l, Measurable fun r => σ t r l
  goes : ∀ r z y, b (nx r z y) = D.nx (b r) z y

variable {nx : R → (k → ℝ) → ℝ → R} {b : R → St k} {σ : ℕ → R → L → k → ℝ}

lemma lostR_meas (K : Keeps D nx b σ) (n) : ∀ t, Measurable fun p : (k → ℝ) × R => lostR D nx σ n t p.1 p.2 := by
  induction n with
  | zero => exact fun _ => measurable_const
  | succ n ih =>
    intro t
    simp only [lostR]
    refine mid_meas fun l => ?_
    refine (short_meas measurable_fst ((K.ms t l).comp measurable_snd)).add (mid_meas fun o => ?_)
    have hz : Measurable fun q : ((k → ℝ) × R) × ℝ => σ t q.1.2 l + D.κ o := ((K.ms t l).comp measurable_fst.snd).add_const _
    refine Measurable.lintegral_prod_right' (f := fun q : ((k → ℝ) × R) × ℝ => nrm D.Y ((σ t q.1.2 l + D.κ o) ⬝ᵥ q.1.1) q.2 * lostR D nx σ n (t + 1) q.1.1 (nx q.1.2 (σ t q.1.2 l + D.κ o) q.2)) ?_
    refine Measurable.mul (meas_normal (meas_dot hz measurable_fst.fst) measurable_const measurable_snd).ennreal_ofReal ?_
    exact (ih (t + 1)).comp (measurable_fst.fst.prodMk (K.mn.comp (measurable_fst.snd.prodMk (hz.prodMk measurable_snd))))

/-- The filter is what is believed, for anything that comes after. -/
lemma bayes_any {f : (k → ℝ) → ℝ → ℝ≥0∞} (hf : Measurable fun p : (k → ℝ) × ℝ => f p.1 p.2) (h : St k) (z : k → ℝ) :
    ∫⁻ w, bel h w * ∫⁻ y, nrm D.Y (z ⬝ᵥ w) y * f w y = ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * f w y := by
  have key : ∀ w y, bel h w * nrm D.Y (z ⬝ᵥ w) y = ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * bel (D.nx h z y) w := fun w y => by
    simp only [bel, nrm, D.nx_spr]
    rw [← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (normal_nonneg _ _ _), Belief.normal_step D.v_pos (spr_pos h)]
    rfl
  have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm D.Y (z ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  have m3 : ∀ y, Measurable fun w => f w y := fun y => hf.comp (measurable_id.prodMk measurable_const)
  have m4 : ∀ w, Measurable fun y => f w y := fun w => hf.comp (measurable_const.prodMk measurable_id)
  calc _ = ∫⁻ w, ∫⁻ y, bel h w * (nrm D.Y (z ⬝ᵥ w) y * f w y) := lintegral_congr fun w => (lintegral_const_mul _ ((Body.nrm_meas _ _).mul (m4 w))).symm
    _ = ∫⁻ y, ∫⁻ w, bel h w * (nrm D.Y (z ⬝ᵥ w) y * f w y) := lintegral_lintegral_swap (((bel_meas h).comp measurable_fst).mul (m1.mul hf)).aemeasurable
    _ = _ := lintegral_congr fun y => by
      have h1 : Measurable fun w => bel (D.nx h z y) w * f w y := (bel_meas _).mul (m3 _)
      rw [← lintegral_const_mul _ h1]
      exact lintegral_congr fun w => by rw [← mul_assoc, key, mul_assoc]

/-- One act, by what is believed. -/
lemma lostR_mean (K : Keeps D nx b σ) (n t r) : ∫⁻ w, bel (b r) w * lostR D nx σ (n + 1) t w r =
    mid fun l => (∫⁻ w, bel (b r) w * ENNReal.ofReal (D.short w (σ t r l))) + mid fun o => ∫⁻ y, ENNReal.ofReal (Belief.normal ((σ t r l + D.κ o) ⬝ᵥ (b r).1) (Belief.spread (D.Y ^ 2) (spr (b r)) (σ t r l + D.κ o)) y) * ∫⁻ w, bel (b (nx r (σ t r l + D.κ o) y)) w * lostR D nx σ n (t + 1) w (nx r (σ t r l + D.κ o) y) := by
  have ml := lostR_meas K n (t + 1)
  have mf : ∀ l o, Measurable fun p : (k → ℝ) × ℝ => lostR D nx σ n (t + 1) p.1 (nx r (σ t r l + D.κ o) p.2) := fun l o =>
    ml.comp (measurable_fst.prodMk (K.mn.comp (measurable_const.prodMk (measurable_const.prodMk measurable_snd))))
  have m0 : ∀ l o, Measurable fun w => ∫⁻ y, nrm D.Y ((σ t r l + D.κ o) ⬝ᵥ w) y * lostR D nx σ n (t + 1) w (nx r (σ t r l + D.κ o) y) := fun l o => by
    refine Measurable.lintegral_prod_right' (f := fun q : (k → ℝ) × ℝ => nrm D.Y ((σ t r l + D.κ o) ⬝ᵥ q.1) q.2 * lostR D nx σ n (t + 1) q.1 (nx r (σ t r l + D.κ o) q.2)) ?_
    exact (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal.mul (mf l o)
  have m1 : ∀ l, Measurable fun w => bel (b r) w * ENNReal.ofReal (D.short w (σ t r l)) := fun l => (bel_meas _).mul (short_meas measurable_id measurable_const)
  have m2 : ∀ l o, Measurable fun w => bel (b r) w * ∫⁻ y, nrm D.Y ((σ t r l + D.κ o) ⬝ᵥ w) y * lostR D nx σ n (t + 1) w (nx r (σ t r l + D.κ o) y) := fun l o => (bel_meas _).mul (m0 l o)
  simp only [lostR, ← mid_mul, mul_add]
  have m3 : ∀ l, Measurable fun w => bel (b r) w * ENNReal.ofReal (D.short w (σ t r l)) + mid fun o => bel (b r) w * ∫⁻ y, nrm D.Y ((σ t r l + D.κ o) ⬝ᵥ w) y * lostR D nx σ n (t + 1) w (nx r (σ t r l + D.κ o) y) := fun l => (m1 l).add (mid_meas (m2 l))
  rw [mid_int _ m3]
  congr 1; funext l
  rw [lintegral_add_left (m1 l), mid_int _ (m2 l)]
  congr 2; funext o
  rw [bayes_any (mf l o)]
  simp only [K.goes]

/-- What an act leaves known along `v`, the other way about. -/
lemma known_step (h : St k) (v z : k → ℝ) (y : ℝ) : v ⬝ᵥ (spr (D.nx h z y))⁻¹ *ᵥ v = v ⬝ᵥ (spr h)⁻¹ *ᵥ v + (v ⬝ᵥ z) ^ 2 / D.Y ^ 2 := by
  rw [D.nx_spr, Belief.stepP_inv D.v_pos (spr_pos h), add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, vecMulVec_mulVec, dotProduct_smul, smul_eq_mul]
  simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm z v]; ring

/-- **A floor for any agent on any record.** `g` are rows of `E`. `v i w` are questions put to it, free to hang on the world: they gain `2 g · v`, and cost what is known along them. What an act tells of them is `ρ` times what it loses, and `A w` which it can't help telling. `s`: how loud act `t` is asked. -/
theorem floor_any (K : Keeps D nx b σ) {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) {v : k → (k → ℝ) → k → ℝ} (mv : ∀ i, Measurable (v i))
    {A : (k → ℝ) → ℝ} (mA : Measurable A) (A0 : ∀ w, 0 ≤ A w) {ρ : ℝ} (hρ : 0 ≤ ρ) (tells : ∀ w a, (lot fun o => ∑ i, (v i w ⬝ᵥ (a + D.κ o)) ^ 2) ≤ A w + ρ * D.short w a)
    {s c : ℕ → ℝ} {C : ℝ} (s0 : ∀ t, 0 ≤ s t) (c0 : ∀ t, 0 ≤ c t) (cC : ∀ t, c t ≤ C) (hc : ∀ t n, ∑ i ∈ range n, s (t + 1 + i) ^ 2 ≤ 2 * D.Y ^ 2 * c t) (n) :
    ∀ t r, ENNReal.ofReal (∑ i ∈ range n, s (t + i)) * ∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) ≤
      ENNReal.ofReal (1 + C * ρ) * (∫⁻ w, bel (b r) w * lostR D nx σ n t w r) + ENNReal.ofReal ((∑ i ∈ range n, s (t + i) ^ 2) / 2) * (∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr (b r))⁻¹ *ᵥ v i w)) + ENNReal.ofReal (∑ i ∈ range n, c (t + i)) * ∫⁻ w, bel (b r) w * ENNReal.ofReal (A w) := by
  have hv := D.v_pos
  have C0 : 0 ≤ C := (c0 0).trans (cC 0)
  have mk : ∀ P : Matrix k k ℝ, Measurable fun w => ∑ i, v i w ⬝ᵥ P *ᵥ v i w := fun P => Finset.measurable_sum _ fun i _ => meas_dot (mv i) (meas_mulVec measurable_const (mv i))
  have mg : Measurable fun w => ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) := (Finset.measurable_sum _ fun i _ => meas_dot measurable_const (mv i)).ennreal_ofReal
  induction n with
  | zero => intro t r; simp
  | succ n ih =>
    intro t r
    set h := b r with hh
    set S := ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) with hS
    set Kn := ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w) with hKn
    set Al := ∫⁻ w, bel h w * ENNReal.ofReal (A w) with hAl
    have k0 : ∀ w, 0 ≤ ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w := fun w => sum_nonneg fun i _ => form_nonneg (spr_pos h).inv _
    -- one act: what is unknown is no less than any question says
    have one : ∀ l, ENNReal.ofReal (s t) * S ≤ (∫⁻ w, bel h w * ENNReal.ofReal (D.short w (σ t r l))) + ENNReal.ofReal (s t ^ 2 / 2) * Kn := fun l => by
      have h1 : ∀ w, ENNReal.ofReal (s t) * (bel h w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) ≤ ENNReal.ofReal ((D.E * spr h).trace / 2) * bel h w + ENNReal.ofReal (s t ^ 2 / 2) * (bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w)) := fun w => by
        have h2 : s t * ∑ i, g i ⬝ᵥ v i w ≤ (D.E * spr h).trace / 2 + s t ^ 2 / 2 * ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w := by
          rw [hg, mul_sum, mul_sum, sum_div, ← sum_add_distrib]
          refine sum_le_sum fun i _ => ?_
          have h3 := upto (spr_pos h).inv (g i) (s t • v i w)
          rw [nonsing_inv_nonsing_inv _ (spr_pos h).det_pos.ne'.isUnit, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct] at h3
          simp only [smul_eq_mul] at h3; linarith
        have h4 := ENNReal.ofReal_le_ofReal h2
        rw [ENNReal.ofReal_mul (s0 t), ENNReal.ofReal_add (by have := tr_nn (D := D) h; positivity) (mul_nonneg (by positivity) (k0 w)), ENNReal.ofReal_mul (by positivity)] at h4
        calc _ = bel h w * (ENNReal.ofReal (s t) * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) := by ring
          _ ≤ bel h w * _ := mul_le_mul_right h4 _
          _ = _ := by ring
      have h5 := lintegral_mono (μ := volume) h1
      rw [int_mul _ (bel_meas h) mg, lintegral_add_left ((bel_meas h).const_mul _), lintegral_const_mul _ (bel_meas h), bel_one, mul_one, int_mul _ (bel_meas h) (mk _).ennreal_ofReal] at h5
      refine h5.trans (add_le_add ?_ le_rfl)
      rw [short_mean]
      exact ENNReal.ofReal_le_ofReal (le_add_of_nonneg_left (short_nn _ _))
    rw [lostR_mean K]
    set Lo : L → O → ℝ≥0∞ := fun l o => ∫⁻ y, ENNReal.ofReal (Belief.normal ((σ t r l + D.κ o) ⬝ᵥ (b r).1) (Belief.spread (D.Y ^ 2) (spr (b r)) (σ t r l + D.κ o)) y) * ∫⁻ w, bel (b (nx r (σ t r l + D.κ o) y)) w * lostR D nx σ n (t + 1) w (nx r (σ t r l + D.κ o) y) with hLo
    set sh : L → ℝ≥0∞ := fun l => ∫⁻ w, bel h w * ENNReal.ofReal (D.short w (σ t r l)) with hsh
    set a := ENNReal.ofReal ((∑ i ∈ range n, s (t + 1 + i) ^ 2) / 2) with ha
    set F := ENNReal.ofReal (1 + C * ρ) with hF
    set B := ENNReal.ofReal (∑ i ∈ range n, c (t + 1 + i)) with hB
    -- later acts
    have after : ∀ l o, ENNReal.ofReal (∑ i ∈ range n, s (t + 1 + i)) * S ≤ F * Lo l o + a * (∫⁻ w, bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2)) + B * Al := fun l o => by
      set z := σ t r l + D.κ o with hz
      set p : ℝ → ℝ≥0∞ := fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) with hp
      have mp : Measurable p := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have e1 : ∀ {G : (k → ℝ) → ℝ≥0∞}, Measurable G → ∫⁻ y, p y * ∫⁻ w, bel (D.nx h z y) w * G w = ∫⁻ w, bel h w * G w := fun hG => stays hG h z
      have h1 : ∀ y, p y * (ENNReal.ofReal (∑ i ∈ range n, s (t + 1 + i)) * ∫⁻ w, bel (D.nx h z y) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) ≤ p y * (F * ∫⁻ w, bel (b (nx r z y)) w * lostR D nx σ n (t + 1) w (nx r z y)) + (p y * (a * ∫⁻ w, bel (D.nx h z y) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2)) + p y * (B * ∫⁻ w, bel (D.nx h z y) w * ENNReal.ofReal (A w))) := fun y => by
        rw [← mul_add, ← mul_add]
        refine mul_le_mul_right ?_ _
        have h2 := ih (t + 1) (nx r z y)
        rw [K.goes] at h2
        have e2 : ∀ w, ∑ i, v i w ⬝ᵥ (spr (D.nx h z y))⁻¹ *ᵥ v i w = ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2 := fun w => by
          rw [sum_div, ← sum_add_distrib]; exact sum_congr rfl fun i _ => known_step h _ z y
        simp only [← hh] at h2
        simp only [e2] at h2
        rw [K.goes, ← hh, ← add_assoc]; exact h2
      have h3 := lintegral_mono (μ := volume) h1
      have mb : ∀ {G : (k → ℝ) → ℝ≥0∞}, Measurable G → Measurable fun y => ∫⁻ w, bel (D.nx h z y) w * G w := fun {G} hG => by
        refine Measurable.lintegral_prod_right' (f := fun q : ℝ × (k → ℝ) => bel (D.nx h z q.1) q.2 * G q.2) ?_
        have hs : ∀ y, spr (D.nx h z y) = Belief.stepP (D.Y ^ 2) z (spr h) := fun y => D.nx_spr h z y
        refine Measurable.mul ?_ (hG.comp measurable_snd)
        have hm : Measurable fun q : ℝ × (k → ℝ) => q.2 - (D.nx h z q.1).1 := measurable_snd.sub ((nx_along h z).fst.comp measurable_fst)
        simp only [bel, hs]
        unfold Belief.normalVec Belief.energy
        exact (((meas_dot hm (meas_mulVec measurable_const hm)).neg.div_const 2).exp.const_mul _).ennreal_ofReal
      have mA' := mA.ennreal_ofReal
      have mK' : Measurable fun w => ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2) := ((mk _).add ((Finset.measurable_sum _ fun i _ => (meas_dot (mv i) measurable_const).pow_const 2).div_const _)).ennreal_ofReal
      have mr : Measurable fun y => p y * (a * ∫⁻ w, bel (D.nx h z y) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2)) := mp.mul ((mb mK').const_mul _)
      have mq : Measurable fun y => p y * (B * ∫⁻ w, bel (D.nx h z y) w * ENNReal.ofReal (A w)) := mp.mul ((mb mA').const_mul _)
      rw [int_add mr mq] at h3
      simp only [mul_left_comm (p _)] at h3
      rw [int_mul _ mp (mb mg), e1 mg, int_mul _ mp (mb mK'), e1 mK', int_mul _ mp (mb mA'), e1 mA', lintegral_const_mul' _ _ ENNReal.ofReal_ne_top] at h3
      rw [add_assoc]; exact h3
    -- what one act tells
    have told : ∀ l, a * (mid fun o => ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2)) ≤ a * Kn + ENNReal.ofReal (c t) * Al + ENNReal.ofReal (C * ρ) * sh l := fun l => by
      have m1 : ∀ o, Measurable fun w => bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2) := fun o => (bel_meas h).mul ((mk _).add ((Finset.measurable_sum _ fun i _ => (meas_dot (mv i) measurable_const).pow_const 2).div_const _)).ennreal_ofReal
      have q0 : ∀ w o, 0 ≤ (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2 := fun w o => div_nonneg (sum_nonneg fun i _ => sq_nonneg _) hv.le
      rw [← mid_int _ m1, ha]
      set x := (∑ i ∈ range n, s (t + 1 + i) ^ 2) / 2 with hx
      have x0 : 0 ≤ x := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) zero_le_two
      have xc : x / D.Y ^ 2 ≤ c t := by rw [div_le_iff₀ hv, hx]; linarith [hc t n]
      have pt : ∀ w, ENNReal.ofReal x * (mid fun o => bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2)) ≤ ENNReal.ofReal x * (bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w)) + ENNReal.ofReal (c t) * (bel h w * ENNReal.ofReal (A w)) + ENNReal.ofReal (C * ρ) * (bel h w * ENNReal.ofReal (D.short w (σ t r l))) := fun w => by
        have sn := short_nn (D := D) w (σ t r l)
        rw [mid_mul, mid_lot fun o => add_nonneg (k0 w) (q0 w o), lot_add, lot_const]
        have h1 : x * (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + lot fun o => (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2) ≤ (x * ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + c t * A w) + (C * ρ) * D.short w (σ t r l) := by
          have e1 : (lot fun o => (∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2) / D.Y ^ 2) = (D.Y ^ 2)⁻¹ * lot fun o => ∑ i, (v i w ⬝ᵥ (σ t r l + D.κ o)) ^ 2 := by rw [← lot_mul]; congr 1; funext o; ring
          rw [e1, mul_add]
          have h2 := mul_le_mul_of_nonneg_left (tells w (σ t r l)) (by positivity : 0 ≤ x * (D.Y ^ 2)⁻¹)
          have h3 : x * (D.Y ^ 2)⁻¹ * (A w + ρ * D.short w (σ t r l)) ≤ c t * (A w + ρ * D.short w (σ t r l)) := mul_le_mul_of_nonneg_right (by rw [← div_eq_mul_inv]; exact xc) (add_nonneg (A0 w) (mul_nonneg hρ sn))
          have h4 : c t * (ρ * D.short w (σ t r l)) ≤ C * (ρ * D.short w (σ t r l)) := mul_le_mul_of_nonneg_right (cC t) (mul_nonneg hρ sn)
          nlinarith
        have h2 := ENNReal.ofReal_le_ofReal h1
        rw [ENNReal.ofReal_mul x0, ENNReal.ofReal_add (add_nonneg (mul_nonneg x0 (k0 w)) (mul_nonneg (c0 t) (A0 w))) (mul_nonneg (mul_nonneg C0 hρ) sn), ENNReal.ofReal_add (mul_nonneg x0 (k0 w)) (mul_nonneg (c0 t) (A0 w)), ENNReal.ofReal_mul x0, ENNReal.ofReal_mul (c0 t), ENNReal.ofReal_mul (mul_nonneg C0 hρ)] at h2
        rw [mul_left_comm]
        refine (mul_le_mul_right h2 (bel h w)).trans (le_of_eq (by ring))
      have mA1 : Measurable fun w => bel h w * ENNReal.ofReal (A w) := (bel_meas h).mul mA.ennreal_ofReal
      have mK1 : Measurable fun w => bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w) := (bel_meas h).mul (mk _).ennreal_ofReal
      have mS1 : Measurable fun w => bel h w * ENNReal.ofReal (D.short w (σ t r l)) := (bel_meas h).mul (short_meas measurable_id measurable_const)
      have h3 := lintegral_mono (μ := volume) pt
      rw [lintegral_const_mul _ (mid_meas m1), int_add' (mK1.const_mul _) (mA1.const_mul _), lintegral_const_mul _ mK1, lintegral_const_mul _ mA1, lintegral_const_mul _ mS1] at h3
      exact h3
    have each : ∀ l, ENNReal.ofReal (∑ i ∈ range (n + 1), s (t + i)) * S ≤ F * (sh l + mid (Lo l)) + ENNReal.ofReal ((∑ i ∈ range (n + 1), s (t + i) ^ 2) / 2) * Kn + ENNReal.ofReal (∑ i ∈ range (n + 1), c (t + i)) * Al := fun l => by
      have h1 := mid_mono (after l)
      rw [mid_const, mid_add, mid_add, mid_const, mid_mul, mid_mul] at h1
      have h2 := add_le_add (h1.trans (add_le_add (add_le_add le_rfl (told l)) le_rfl)) (one l)
      have sh' : ∀ f : ℕ → ℝ, ∑ i ∈ range (n + 1), f (t + i) = ∑ i ∈ range n, f (t + 1 + i) + f t := fun f => by
        rw [sum_range_succ', add_zero]; congr 1; exact sum_congr rfl fun i _ => by rw [show t + (i + 1) = t + 1 + i by ring]
      rw [sh' s, sh' c, sh' (fun i => s i ^ 2), add_div, ENNReal.ofReal_add (sum_nonneg fun i _ => s0 _) (s0 t), ENNReal.ofReal_add (sum_nonneg fun i _ => c0 _) (c0 t), ENNReal.ofReal_add (div_nonneg (sum_nonneg fun i _ => sq_nonneg _) zero_le_two) (by positivity), add_mul]
      refine h2.trans (le_of_eq ?_)
      have eF : F = 1 + ENNReal.ofReal (C * ρ) := by rw [hF, ENNReal.ofReal_add zero_le_one (mul_nonneg C0 hρ), ENNReal.ofReal_one]
      rw [← ha, ← hB]; rw [mul_add F, add_mul]
      have eF' : F * sh l = sh l + ENNReal.ofReal (C * ρ) * sh l := by rw [eF, add_mul, one_mul]
      rw [eF']; ring
    have h1 := mid_mono each
    rw [mid_const, mid_add, mid_add, mid_const, mid_const, mid_mul] at h1
    exact h1

/-! ### Directions no kick tells, with no axes shared -/

/-- `P` picks out the directions the kicks tell nothing of, in the measure of `Q`; there are `m`. -/
structure Dark (D : Body k O) (P : Matrix k k ℝ) (m : ℝ) : Prop where
  symm : Pᵀ = P
  proj : P * D.E * P = P
  calm : ∀ o, P *ᵥ D.κ o = 0
  many : (D.E * P).trace = m

section Open
variable {P : Matrix k k ℝ} {m : ℝ}

lemma move {M : Matrix k k ℝ} (hM : Mᵀ = M) (x y : k → ℝ) : x ⬝ᵥ M *ᵥ y = (M *ᵥ x) ⬝ᵥ y := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hM]

lemma QE : D.Q * D.E = 1 := mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 D.hQ.isUnit)
lemma EQ : D.E * D.Q = 1 := nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).1 D.hQ.isUnit)
lemma Q_symm : D.Qᵀ = D.Q := by simpa [conjTranspose_eq_transpose_of_trivial] using D.hQ.isHermitian.eq

/-- `P` as a square in the measure of `E`. -/
lemma dark_sq (hP : P * D.E * P = P) (sP : Pᵀ = P) (x y : k → ℝ) : (P *ᵥ x) ⬝ᵥ D.E *ᵥ (P *ᵥ y) = x ⬝ᵥ P *ᵥ y := by
  rw [← move sP, mulVec_mulVec, mulVec_mulVec, hP]

lemma dark_nn (h : Dark D P m) (x : k → ℝ) : 0 ≤ x ⬝ᵥ P *ᵥ x := by rw [← dark_sq h.proj h.symm]; exact form_nonneg D.E_pos _

/-- They are some of all directions. -/
lemma dark_le (hP : P * D.E * P = P) (sP : Pᵀ = P) (x : k → ℝ) : x ⬝ᵥ P *ᵥ x ≤ x ⬝ᵥ D.Q *ᵥ x := by
  have h1 := form_nonneg D.E_pos (D.Q *ᵥ x - P *ᵥ x)
  have h2 : D.E *ᵥ (D.Q *ᵥ x) = x := by rw [mulVec_mulVec, EQ, one_mulVec]
  have h3 : (D.Q *ᵥ x) ⬝ᵥ D.E *ᵥ (P *ᵥ x) = x ⬝ᵥ P *ᵥ x := by rw [move D.E_symm, h2]
  rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, h3, dark_sq hP sP, h2, dotProduct_comm, dotProduct_comm (P *ᵥ x) x] at h1
  linarith

/-- The dark directions but the one the best place lies along. -/
noncomputable def rest (P : Matrix k k ℝ) (u : k → ℝ) : Matrix k k ℝ := P - (u ⬝ᵥ P *ᵥ u)⁻¹ • vecMulVec (P *ᵥ u) (P *ᵥ u)

lemma rest_symm (h : Pᵀ = P) (u : k → ℝ) : (rest P u)ᵀ = rest P u := by rw [rest, transpose_sub, transpose_smul, transpose_vecMulVec, h]

lemma rest_vec (P : Matrix k k ℝ) (u x : k → ℝ) : rest P u *ᵥ x = P *ᵥ x - ((u ⬝ᵥ P *ᵥ u)⁻¹ * ((P *ᵥ u) ⬝ᵥ x)) • (P *ᵥ u) := by
  rw [rest, sub_mulVec, smul_mulVec, vecMulVec_mulVec]; ext i; simp; ring

/-- Going to the best place tells nothing of the rest. -/
lemma rest_best (h : Dark D P m) (u : k → ℝ) : rest P u *ᵥ u = 0 := by
  rw [rest_vec, dotProduct_comm (P *ᵥ u) u]
  by_cases h0 : u ⬝ᵥ P *ᵥ u = 0
  · have : P *ᵥ u = 0 := by
      by_contra hne
      have h1 := D.E_pos.dotProduct_mulVec_pos hne
      rw [star_trivial, dark_sq h.proj h.symm, h0] at h1; exact lt_irrefl _ h1
    rw [this]; simp
  · rw [inv_mul_cancel₀ h0, one_smul, sub_self]

lemma rest_calm (h : Dark D P m) (u : k → ℝ) (o : O) : rest P u *ᵥ D.κ o = 0 := by
  rw [rest_vec, ← move h.symm, h.calm]; simp

lemma rest_proj (h : Dark D P m) (u : k → ℝ) : rest P u * D.E * rest P u = rest P u := by
  refine mulVec_injective (funext fun x => ?_)
  rw [← mulVec_mulVec, ← mulVec_mulVec]
  have h1 : ∀ y, rest P u *ᵥ (D.E *ᵥ (P *ᵥ y)) = rest P u *ᵥ y := fun y => by
    have e1 : P *ᵥ (D.E *ᵥ (P *ᵥ y)) = P *ᵥ y := by rw [mulVec_mulVec, mulVec_mulVec, h.proj]
    rw [rest_vec, rest_vec, e1, dark_sq h.proj h.symm, move h.symm u y]
  conv_lhs => rw [rest_vec P u x, mulVec_sub, mulVec_sub, mulVec_smul, mulVec_smul, h1, h1, rest_best h, smul_zero, sub_zero]

lemma rest_many (h : Dark D P m) (u : k → ℝ) : m - 1 ≤ (D.E * rest P u).trace := by
  have h1 : (D.E * vecMulVec (P *ᵥ u) (P *ᵥ u)).trace = u ⬝ᵥ P *ᵥ u := by
    rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm, dark_sq h.proj h.symm]
  rw [rest, Matrix.mul_sub, trace_sub, Matrix.mul_smul, trace_smul, h1, h.many, smul_eq_mul]
  by_cases h0 : u ⬝ᵥ P *ᵥ u = 0
  · rw [h0]; norm_num
  · rw [inv_mul_cancel₀ h0]

/-- What the questions along `P` cost: a trace. -/
lemma ask_cost {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) (hP : P * D.E * P = P) (sP : Pᵀ = P) (K : Matrix k k ℝ) : ∑ i, (P *ᵥ g i) ⬝ᵥ K *ᵥ (P *ᵥ g i) = (P * K).trace := by
  have h1 : ∀ i, (P *ᵥ g i) ⬝ᵥ K *ᵥ (P *ᵥ g i) = g i ⬝ᵥ (P * K * P) *ᵥ g i := fun i => by rw [← move sP, mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc]
  simp only [h1]
  rw [← hg, ← Matrix.mul_assoc, trace_mul_comm, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hP]

lemma ask_low (hP : P * D.E * P = P) (sP : Pᵀ = P) {K : Matrix k k ℝ} (hK : K.PosDef) : (P * K).trace ≤ (D.Q * K).trace := by
  obtain ⟨H, _, h1⟩ := Belief.exists_factor hK
  rw [trace_mul_comm P, trace_mul_comm D.Q, h1, tr_form, tr_form]
  exact sum_le_sum fun i _ => dark_le hP sP _

lemma ask_tells {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) (hP : P * D.E * P = P) (sP : Pᵀ = P) (z : k → ℝ) : ∑ i, ((P *ᵥ g i) ⬝ᵥ z) ^ 2 = z ⬝ᵥ P *ᵥ z := by
  have h1 := ask_cost hg hP sP (vecMulVec z z)
  have h2 : ∀ i, ((P *ᵥ g i) ⬝ᵥ z) ^ 2 = (P *ᵥ g i) ⬝ᵥ vecMulVec z z *ᵥ (P *ᵥ g i) := fun i => by
    rw [vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    rw [dotProduct_comm z]; ring
  simp only [h2, h1]
  rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm]

lemma rest_meas (P : Matrix k k ℝ) (g : k → ℝ) : Measurable fun w : k → ℝ => rest P (D.E *ᵥ w) *ᵥ g := by
  have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
  have h2 : Measurable fun w : k → ℝ => P *ᵥ (D.E *ᵥ w) := meas_mulVec measurable_const h1
  simp only [rest_vec]
  exact ((((meas_dot h1 h2).inv).mul (meas_dot h2 measurable_const)).smul h2).const_sub _

/-- **Any agent on any record loses `(m - 1) Y √N / 2`**, less a number that `N` isn't in, where the kicks leave `m` directions dark: the body of the file read, the pay seen with normal chance, any `Q`, no axes. -/
theorem floor_open (K : Keeps D nx b σ) (h : Dark D P m) (N : ℕ) (r : R) :
    ENNReal.ofReal ((m - 1) * D.Y * √N) ≤ 2 * (∫⁻ w, bel (b r) w * lostR D nx σ N 0 w r) + ENNReal.ofReal (D.Y ^ 2 / 2 * (D.Q * (spr (b r))⁻¹).trace) := by
  have hY := D.hY
  rcases Nat.eq_zero_or_pos N with h0 | hN
  · subst h0; simp
  have nn : (0 : ℝ) < N := by exact_mod_cast hN
  have sq : √(N : ℝ) * √N = N := Real.mul_self_sqrt nn.le
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 nn
  obtain ⟨g, hg⟩ := D.rows
  set a : ℝ := D.Y / √N with ha
  have a2 : a ^ 2 = D.Y ^ 2 / N := by rw [ha, div_pow, Real.sq_sqrt nn.le]
  have aN : N * a = D.Y * √N := by rw [ha]; field_simp; nlinarith
  have hP := fun w : k → ℝ => rest_proj h (D.E *ᵥ w)
  have sP := fun w : k → ℝ => rest_symm h.symm (D.E *ᵥ w)
  have key := floor_any (s := fun t => if t < N then a else 0) (c := fun _ => 1 / 2) (C := 1 / 2) (ρ := 2) (A := fun _ => 0) K hg (v := fun i w => rest P (D.E *ᵥ w) *ᵥ g i) (fun i => rest_meas P (g i)) measurable_const (fun _ => le_rfl) zero_le_two (fun w z => by
      have e1 : ∀ o, ∑ i, ((rest P (D.E *ᵥ w) *ᵥ g i) ⬝ᵥ (z + D.κ o)) ^ 2 = (z - D.E *ᵥ w) ⬝ᵥ rest P (D.E *ᵥ w) *ᵥ (z - D.E *ᵥ w) := fun o => by
        rw [ask_tells hg (hP w) (sP w), mulVec_add, rest_calm h, add_zero, mulVec_sub, rest_best h, sub_zero, dotProduct_comm, dotProduct_add, dotProduct_comm _ (D.κ o), move (sP w) (D.κ o), rest_calm h, zero_dotProduct, add_zero, sub_dotProduct, move (sP w) (D.E *ᵥ w), rest_best h, zero_dotProduct, sub_zero, dotProduct_comm]
      simp only [e1, lot_const]
      have := dark_le (hP w) (sP w) (z - D.E *ᵥ w)
      simp only [Body.short]; linarith) (fun t => by split_ifs <;> positivity) (fun _ => by norm_num) (fun _ => le_rfl) (fun t n => by
      have h1 : ∑ i ∈ range n, (if t + 1 + i < N then a else 0) ^ 2 ≤ N * a ^ 2 := by
        calc _ = ∑ i ∈ (range n).filter (fun i => t + 1 + i < N), a ^ 2 := by rw [sum_filter]; exact sum_congr rfl fun i _ => by split_ifs <;> simp
          _ ≤ ∑ i ∈ range N, a ^ 2 := sum_le_sum_of_subset_of_nonneg (fun i hi => by simp only [mem_filter, mem_range] at hi ⊢; omega) fun _ _ _ => sq_nonneg _
          _ = _ := by simp
      refine h1.trans (le_of_eq ?_); rw [a2]; field_simp) N 0 r
  have e2 : ∑ i ∈ range N, (if 0 + i < N then a else 0) = N * a := by
    rw [sum_congr rfl fun i hi => ite_eq_left (by simpa using mem_range.1 hi)]; simp
  have e3 : ∑ i ∈ range N, (if 0 + i < N then a else 0) ^ 2 = N * a ^ 2 := by
    rw [sum_congr rfl fun i hi => by rw [ite_eq_left (by simpa using mem_range.1 hi)]]; simp
  simp only [e2, e3, ENNReal.ofReal_zero, mul_zero, lintegral_zero, add_zero] at key
  have low : ENNReal.ofReal (m - 1) ≤ ∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ rest P (D.E *ᵥ w) *ᵥ g i) := by
    calc _ = ∫⁻ w, ENNReal.ofReal (m - 1) * bel (b r) w := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
      _ ≤ _ := lintegral_mono fun w => by
        rw [mul_comm]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
        rw [← hg]; exact rest_many h _
  have high : ∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, (rest P (D.E *ᵥ w) *ᵥ g i) ⬝ᵥ (spr (b r))⁻¹ *ᵥ (rest P (D.E *ᵥ w) *ᵥ g i)) ≤ ENNReal.ofReal (D.Q * (spr (b r))⁻¹).trace := by
    calc _ ≤ ∫⁻ w, ENNReal.ofReal (D.Q * (spr (b r))⁻¹).trace * bel (b r) w := lintegral_mono fun w => by
          rw [mul_comm (ENNReal.ofReal _)]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
          rw [ask_cost hg (hP w) (sP w)]; exact ask_low (hP w) (sP w) (spr_pos _).inv
      _ = _ := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
  have aa : 0 ≤ N * a := by rw [aN]; positivity
  calc _ = ENNReal.ofReal (N * a) * ENNReal.ofReal (m - 1) := by rw [← ENNReal.ofReal_mul aa, aN]; congr 1; ring
    _ ≤ _ := mul_le_mul_right low _
    _ ≤ _ := key
    _ ≤ _ := by
      refine add_le_add (le_of_eq ?_) ((mul_le_mul_right high _).trans (le_of_eq ?_))
      · norm_num
      · rw [← ENNReal.ofReal_mul (by positivity)]; congr 1; rw [a2]; field_simp
end Open

/-! ### One dark direction: `N^(1/4)` for any agent -/

section Lone
variable {p : k → ℝ}

lemma dark_one (h1 : p ⬝ᵥ D.E *ᵥ p = 1) (h2 : ∀ o, p ⬝ᵥ D.κ o = 0) : Dark D (vecMulVec p p) 1 where
  symm := transpose_vecMulVec _ _
  proj := by rw [vecMulVec_mul, vecMulVec_mul_vecMulVec, ← mulVec_transpose, D.E_symm, dotProduct_comm, h1, one_smul]
  calm := fun o => by rw [vecMulVec_mulVec, h2]; simp
  many := by rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm, h1]

lemma one_form (p x : k → ℝ) : x ⬝ᵥ vecMulVec p p *ᵥ x = (p ⬝ᵥ x) ^ 2 := by
  rw [vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm x]; ring

/-- How near the best place lies to nought along `p`, from 0 to 1. -/
noncomputable def near (D : Body k O) (p : k → ℝ) (q : ℝ) (w : k → ℝ) : ℝ := q / (q + ((D.E *ᵥ p) ⬝ᵥ w) ^ 2)

lemma near_meas (q : ℝ) : Measurable (near D p q) := (((meas_dot measurable_const measurable_id).pow_const 2).const_add q).const_div q

/-- Any agent, by how often the best place tells little of `p`. -/
theorem floor_near (K : Keeps D nx b σ) (h1 : p ⬝ᵥ D.E *ᵥ p = 1) (h2 : ∀ o, p ⬝ᵥ D.κ o = 0) {N : ℕ} (hN : 0 < N) (r : R) :
    ENNReal.ofReal (D.Y * √N / 2) * (∫⁻ w, bel (b r) w * ENNReal.ofReal (near D p (D.Y / √N) w)) ≤
      ENNReal.ofReal (3 / 2) * (∫⁻ w, bel (b r) w * lostR D nx σ N 0 w r) + ENNReal.ofReal (D.Y ^ 2 / 8 * (D.Q * (spr (b r))⁻¹).trace + D.Y * √N / 4) * ∫⁻ w, bel (b r) w * ENNReal.ofReal (near D p (D.Y / √N) w) := by
  have hY := D.hY
  have h := dark_one h1 h2
  have nn : (0 : ℝ) < N := by exact_mod_cast hN
  have sq : √(N : ℝ) * √N = N := Real.mul_self_sqrt nn.le
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 nn
  obtain ⟨g, hg⟩ := D.rows
  set q := D.Y / √N with hq
  have q0 : 0 < q := by positivity
  set f := near D p q with hf
  have f0 : ∀ w, 0 ≤ f w := fun w => by simp only [hf, near]; positivity
  have f1 : ∀ w, f w ≤ 1 := fun w => by simp only [hf, near]; rw [div_le_one (by positivity)]; nlinarith [sq_nonneg ((D.E *ᵥ p) ⬝ᵥ w)]
  have mf : Measurable f := near_meas q
  have fu : ∀ w, f w ^ 2 * (p ⬝ᵥ D.E *ᵥ w) ^ 2 ≤ q * f w := fun w => by
    have e : p ⬝ᵥ D.E *ᵥ w = (D.E *ᵥ p) ⬝ᵥ w := move D.E_symm _ _
    rw [e]; simp only [hf, near]
    set x := ((D.E *ᵥ p) ⬝ᵥ w) ^ 2 with hx
    have x0 : 0 ≤ x := sq_nonneg _
    have hd : 0 < q + x := by positivity
    rw [div_pow, div_mul_eq_mul_div, ← mul_div_assoc, div_le_div_iff₀ (by positivity) hd]
    have : 0 ≤ q ^ 2 * (q + x) * q := by positivity
    nlinarith
  set a : ℝ := q / 2 with ha
  have a2 : a ^ 2 = D.Y ^ 2 / (4 * N) := by rw [ha, hq, div_pow, div_pow, Real.sq_sqrt nn.le]; field_simp; norm_num
  have aN : N * a = D.Y * √N / 2 := by rw [ha, hq]; field_simp; nlinarith
  set P := vecMulVec p p with hPd
  have key := floor_any (s := fun t => if t < N then a else 0) (c := fun _ => 1 / 8) (C := 1 / 8) (ρ := 4) (A := fun w => 2 * q * f w) K hg (v := fun i w => f w • (P *ᵥ g i)) (fun i => mf.smul measurable_const) (mf.const_mul _) (fun w => mul_nonneg (by positivity) (f0 w)) (by norm_num) (fun w z => by
      have e1 : ∀ o, ∑ i, ((f w • (P *ᵥ g i)) ⬝ᵥ (z + D.κ o)) ^ 2 = f w ^ 2 * (p ⬝ᵥ z) ^ 2 := fun o => by
        simp only [smul_dotProduct, smul_eq_mul, mul_pow]
        rw [← mul_sum, ask_tells hg h.proj h.symm, one_form, dotProduct_add, h2, add_zero]
      simp only [e1, lot_const]
      have e2 := dark_le h.proj h.symm (z - D.E *ᵥ w)
      rw [one_form, dotProduct_sub] at e2
      have e3 := fu w
      have e4 : f w ^ 2 ≤ 1 := by nlinarith [f0 w, f1 w]
      have e5 := mul_le_mul_of_nonneg_right e4 (sq_nonneg (p ⬝ᵥ z - p ⬝ᵥ D.E *ᵥ w))
      have e6 := mul_nonneg (sq_nonneg (f w)) (sq_nonneg (p ⬝ᵥ z - 2 * p ⬝ᵥ D.E *ᵥ w))
      simp only [Body.short]; nlinarith) (fun t => by split_ifs <;> positivity) (fun _ => by norm_num) (fun _ => le_rfl) (fun t n => by
      have h1 : ∑ i ∈ range n, (if t + 1 + i < N then a else 0) ^ 2 ≤ N * a ^ 2 := by
        calc _ = ∑ i ∈ (range n).filter (fun i => t + 1 + i < N), a ^ 2 := by rw [sum_filter]; exact sum_congr rfl fun i _ => by split_ifs <;> simp
          _ ≤ ∑ i ∈ range N, a ^ 2 := sum_le_sum_of_subset_of_nonneg (fun i hi => by simp only [mem_filter, mem_range] at hi ⊢; omega) fun _ _ _ => sq_nonneg _
          _ = _ := by simp
      refine h1.trans (le_of_eq ?_); rw [a2]; field_simp; norm_num) N 0 r
  have e2 : ∑ i ∈ range N, (if 0 + i < N then a else 0) = N * a := by
    rw [sum_congr rfl fun i hi => ite_eq_left (by simpa using mem_range.1 hi)]; simp
  have e3 : ∑ i ∈ range N, (if 0 + i < N then a else 0) ^ 2 = N * a ^ 2 := by
    rw [sum_congr rfl fun i hi => by rw [ite_eq_left (by simpa using mem_range.1 hi)]]; simp
  simp only [e2, e3] at key
  have gs : ∀ w, ∑ i, g i ⬝ᵥ f w • (P *ᵥ g i) = f w := fun w => by
    simp only [dotProduct_smul, smul_eq_mul]; rw [← mul_sum, ← hg, h.many, mul_one]
  simp only [gs] at key
  have mF : Measurable fun w => ENNReal.ofReal (f w) := mf.ennreal_ofReal
  have trn : 0 ≤ (D.Q * (spr (b r))⁻¹).trace := by
    obtain ⟨H, _, e⟩ := Belief.exists_factor D.hQ
    rw [e, tr_form]; exact sum_nonneg fun i _ => form_nonneg (spr_pos _).inv _
  have high : ∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, (f w • (P *ᵥ g i)) ⬝ᵥ (spr (b r))⁻¹ *ᵥ (f w • (P *ᵥ g i))) ≤ ENNReal.ofReal (D.Q * (spr (b r))⁻¹).trace * ∫⁻ w, bel (b r) w * ENNReal.ofReal (f w) := by
    rw [← int_mul _ (bel_meas _) mF]
    refine lintegral_mono fun w => ?_
    rw [mul_left_comm]; refine mul_le_mul_right ?_ _
    rw [← ENNReal.ofReal_mul trn]
    refine ENNReal.ofReal_le_ofReal ?_
    simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    rw [← mul_sum, ← mul_sum, ask_cost hg h.proj h.symm]
    have h3 := ask_low h.proj h.symm (spr_pos (b r)).inv
    have h4 := ask_cost hg h.proj h.symm (spr (b r))⁻¹
    have h5 : 0 ≤ (P * (spr (b r))⁻¹).trace := by rw [← h4]; exact sum_nonneg fun i _ => form_nonneg (spr_pos _).inv _
    have h6 : f w * (P * (spr (b r))⁻¹).trace ≤ (P * (spr (b r))⁻¹).trace := mul_le_of_le_one_left h5 (f1 w)
    calc _ ≤ f w * (P * (spr (b r))⁻¹).trace := mul_le_mul_of_nonneg_left h6 (f0 w)
      _ ≤ f w * _ := mul_le_mul_of_nonneg_left h3 (f0 w)
      _ = _ := mul_comm _ _
  have al : ∫⁻ w, bel (b r) w * ENNReal.ofReal (2 * q * f w) = ENNReal.ofReal (2 * q) * ∫⁻ w, bel (b r) w * ENNReal.ofReal (f w) := by
    rw [← int_mul _ (bel_meas _) mF]
    exact lintegral_congr fun w => by rw [ENNReal.ofReal_mul (by positivity)]; ring
  rw [al, aN] at key
  refine key.trans ?_
  rw [show (1 : ℝ) + 1 / 8 * 4 = 3 / 2 by norm_num, add_assoc]
  refine add_le_add le_rfl ?_
  rw [ENNReal.ofReal_add (by positivity) (by positivity), add_mul]
  refine add_le_add ((mul_le_mul_right high _).trans (le_of_eq ?_)) (le_of_eq ?_)
  · rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]; congr 2; rw [a2]; field_simp; ring
  · rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]; congr 2
    simp only [sum_const, card_range, nsmul_eq_mul]; rw [hq]; field_simp; nlinarith

/-- How often the best place lies within `t` of nought along a line. -/
lemma near_low (h : St k) (x : k → ℝ) {t : ℝ} (ht : 0 < t) :
    ENNReal.ofReal (t / (4 * √(2 * Real.pi * (t ^ 2 + x ⬝ᵥ spr h *ᵥ x))) * Real.exp (-(((x ⬝ᵥ h.1) ^ 2 + t ^ 2) / (t ^ 2 + x ⬝ᵥ spr h *ᵥ x)))) ≤ ∫⁻ w, bel h w * ENNReal.ofReal (t ^ 2 / (t ^ 2 + (x ⬝ᵥ w) ^ 2)) := by
  set V := t ^ 2 + x ⬝ᵥ spr h *ᵥ x with hV
  have V0 : 0 < V := by have := form_nonneg (spr_pos h) x; positivity
  set f : ℝ → ℝ := fun y => t ^ 2 / (t ^ 2 + y ^ 2) with hf
  have f0 : ∀ y, 0 ≤ f y := fun y => by simp only [hf]; positivity
  have mf : Measurable f := ((measurable_id.pow_const 2).const_add _).const_div _
  have smear : ∀ c, ∫⁻ y, nrm t c y * ENNReal.ofReal (f y) ≤ ENNReal.ofReal 4 * ENNReal.ofReal (f c) := fun c => by
    calc _ ≤ ∫⁻ y, nrm t c y * ENNReal.ofReal (2 * f c + 2 * f c / t ^ 2 * (y - c) ^ 2) := lintegral_mono fun y => by
          refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
          simp only [hf]
          have h1 : t ^ 2 + c ^ 2 ≤ 2 * (1 + (y - c) ^ 2 / t ^ 2) * (t ^ 2 + y ^ 2) := by
            have h2 : (y - c) ^ 2 / t ^ 2 * t ^ 2 = (y - c) ^ 2 := by field_simp
            have h3 : 0 ≤ (y - c) ^ 2 / t ^ 2 * y ^ 2 := by positivity
            nlinarith [sq_nonneg (2 * y - c)]
          have h4 : 2 * (t ^ 2 / (t ^ 2 + c ^ 2)) + 2 * (t ^ 2 / (t ^ 2 + c ^ 2)) / t ^ 2 * (y - c) ^ 2 = t ^ 2 * (2 * (1 + (y - c) ^ 2 / t ^ 2)) / (t ^ 2 + c ^ 2) := by field_simp
          rw [h4, div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [mul_le_mul_of_nonneg_left h1 (sq_nonneg t)]
      _ = _ := by
        have e : ∀ y, nrm t c y * ENNReal.ofReal (2 * f c + 2 * f c / t ^ 2 * (y - c) ^ 2) = ENNReal.ofReal (2 * f c) * nrm t c y + ENNReal.ofReal (2 * f c / t ^ 2) * (nrm t c y * ENNReal.ofReal ((y - c) ^ 2)) := fun y => by
          rw [ENNReal.ofReal_add (by have := f0 c; positivity) (by have := f0 c; positivity), ENNReal.ofReal_mul (p := 2 * f c / t ^ 2) (by have := f0 c; positivity)]; ring
        simp only [e]
        have m1 : Measurable fun y : ℝ => nrm t c y * ENNReal.ofReal ((y - c) ^ 2) := (Body.nrm_meas _ _).mul ((measurable_id.sub_const c).pow_const 2).ennreal_ofReal
        have m2 : ∫⁻ y, nrm t c y * ENNReal.ofReal ((y - c) ^ 2) = ENNReal.ofReal (t ^ 2) := by
          refine (Memory.nrm_square (by positivity) c c).trans ?_
          rw [sub_self, zero_pow two_ne_zero, ENNReal.ofReal_zero, zero_add]
        have f2 := f0 c
        rw [lintegral_add_left ((Body.nrm_meas _ _).const_mul _), lintegral_const_mul _ (Body.nrm_meas _ _), nrm_one ht, lintegral_const_mul _ m1, m2, mul_one, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by norm_num)]
        congr 1; field_simp; ring
  have key := through h x ht (g := fun y => ENNReal.ofReal (f y)) mf.ennreal_ofReal
  set c := (√(2 * Real.pi * V))⁻¹ * Real.exp (-(((x ⬝ᵥ h.1) ^ 2 + t ^ 2) / V)) with hc
  have c0 : 0 ≤ c := by positivity
  have low : ENNReal.ofReal (t * c) ≤ ∫⁻ y, ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (t ^ 2) (spr h) x) y) * ENNReal.ofReal (f y) := by
    calc _ = ∫⁻ y in Set.Icc (-t) t, ENNReal.ofReal (c / 2) := by
          rw [setLIntegral_const, Real.volume_Icc, ← ENNReal.ofReal_mul (by positivity)]; congr 1; ring
      _ ≤ ∫⁻ y in Set.Icc (-t) t, ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (t ^ 2) (spr h) x) y) * ENNReal.ofReal (f y) := by
          refine setLIntegral_mono' measurableSet_Icc fun y hy => ?_
          rw [← ENNReal.ofReal_mul (normal_nonneg _ _ _)]
          refine ENNReal.ofReal_le_ofReal ?_
          have y2 : y ^ 2 ≤ t ^ 2 := sq_le_sq' hy.1 hy.2
          have h1 : 1 / 2 ≤ f y := by simp only [hf]; rw [div_le_div_iff₀ (by norm_num) (by positivity)]; linarith
          have h2 : c ≤ Belief.normal (x ⬝ᵥ h.1) (Belief.spread (t ^ 2) (spr h) x) y := by
            rw [Belief.normal, Belief.spread, ← hV, hc]
            refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
            rw [neg_div, neg_le_neg_iff, div_le_div_iff₀ (by positivity) V0]
            rw [show V⁻¹ * (y - x ⬝ᵥ h.1) ^ 2 * V = (y - x ⬝ᵥ h.1) ^ 2 by field_simp]
            linarith [(show (y - x ⬝ᵥ h.1) ^ 2 ≤ 2 * ((x ⬝ᵥ h.1) ^ 2 + t ^ 2) by nlinarith [sq_nonneg (y + x ⬝ᵥ h.1)])]
          calc c / 2 = c * (1 / 2) := by ring
            _ ≤ _ := mul_le_mul h2 h1 (by norm_num) (c0.trans h2)
      _ ≤ _ := setLIntegral_le_lintegral _ _
  rw [← key] at low
  have mid1 : ∫⁻ w, bel h w * ∫⁻ y, nrm t (x ⬝ᵥ w) y * ENNReal.ofReal (f y) ≤ ENNReal.ofReal 4 * ∫⁻ w, bel h w * ENNReal.ofReal (f (x ⬝ᵥ w)) := by
    have m3 : Measurable fun w : k → ℝ => ENNReal.ofReal (f (x ⬝ᵥ w)) := (mf.comp (meas_dot measurable_const measurable_id)).ennreal_ofReal
    rw [← int_mul _ (bel_meas h) m3]
    refine lintegral_mono fun w => ?_
    rw [mul_left_comm]; exact mul_le_mul_right (smear _) _
  have h3 := mul_le_mul_right (low.trans mid1) (ENNReal.ofReal (1 / 4))
  rw [← ENNReal.ofReal_mul (by norm_num), ← mul_assoc (ENNReal.ofReal _), ← ENNReal.ofReal_mul (by norm_num), show (1 / 4 : ℝ) * 4 = 1 by norm_num, ENNReal.ofReal_one, one_mul] at h3
  refine le_trans (le_of_eq ?_) h3
  congr 1; rw [hc]; field_simp

/-- **Any agent on any record loses `N^(1/4)` where the kicks leave one direction dark** (others may be dark too): `Y^(3/2) N^(1/4)` times a number of the prior, less what falls as `N^(-1/4)`. The body of the file read, the pay seen with normal chance. -/
theorem floor_lone (K : Keeps D nx b σ) (h1 : p ⬝ᵥ D.E *ᵥ p = 1) (h2 : ∀ o, p ⬝ᵥ D.κ o = 0) {N : ℕ} (hN : 0 < N) (r : R) (big : D.Y * (D.Q * (spr (b r))⁻¹).trace ≤ √N) {V M : ℝ} (hV : (D.E *ᵥ p) ⬝ᵥ spr (b r) *ᵥ (D.E *ᵥ p) + D.Y ≤ V) (hM : ((D.E *ᵥ p) ⬝ᵥ (b r).1) ^ 2 + D.Y ≤ M * (D.E *ᵥ p) ⬝ᵥ spr (b r) *ᵥ (D.E *ᵥ p)) :
    ENNReal.ofReal (Real.exp (-M) / (48 * √(2 * Real.pi * V)) * (D.Y * √D.Y) * √√N) ≤ ∫⁻ w, bel (b r) w * lostR D nx σ N 0 w r := by
  have hY := D.hY
  have key := floor_near K h1 h2 hN r
  have nn : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set v := √√(N : ℝ) with hv
  have v2 : v ^ 2 = √N := Real.sq_sqrt (Real.sqrt_nonneg _)
  have n1 : 1 ≤ √(N : ℝ) := Real.one_le_sqrt.2 nn
  have v0 : 0 < v := Real.sqrt_pos.2 (by linarith)
  set I := ∫⁻ w, bel (b r) w * ENNReal.ofReal (near D p (D.Y / √N) w) with hI
  have I1 : I ≠ ⊤ := by
    refine ne_top_of_le_ne_top ENNReal.one_ne_top ((lintegral_mono fun w => ?_).trans (bel_one (b r)).le)
    refine mul_le_of_le_one_right' ?_
    rw [← ENNReal.ofReal_one]; refine ENNReal.ofReal_le_ofReal ?_
    rw [near, div_le_one (by positivity)]; nlinarith [sq_nonneg ((D.E *ᵥ p) ⬝ᵥ w)]
  -- how often little is told
  set t := √D.Y / v with ht
  have t0 : 0 < t := by positivity
  have t2 : t ^ 2 = D.Y / √N := by rw [ht, div_pow, Real.sq_sqrt hY.le, v2]
  have tY : t ^ 2 ≤ D.Y := by rw [t2]; exact div_le_self hY.le n1
  have h3 := near_low (b r) (D.E *ᵥ p) t0
  set S := (D.E *ᵥ p) ⬝ᵥ spr (b r) *ᵥ (D.E *ᵥ p) with hS
  have hp : D.E *ᵥ p ≠ 0 := fun e => by rw [e, dotProduct_zero] at h1; exact zero_ne_one h1
  have S0 : 0 < S := by simpa only [star_trivial] using (spr_pos (b r)).dotProduct_mulVec_pos hp
  rw [t2] at h3
  change _ ≤ I at h3
  have low : ENNReal.ofReal (t / (4 * √(2 * Real.pi * V)) * Real.exp (-M)) ≤ I := by
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) h3
    rw [← t2]
    refine mul_le_mul (div_le_div_of_nonneg_left t0.le (by positivity) (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (by linarith) (by positivity))) (by norm_num))) (Real.exp_le_exp.2 (neg_le_neg ?_)) (Real.exp_pos _).le (by positivity)
    rw [div_le_iff₀ (by positivity)]
    have M0 : 0 ≤ M := by
      by_contra hneg
      have := mul_neg_of_neg_of_pos (not_le.1 hneg) S0
      nlinarith [sq_nonneg ((D.E *ᵥ p) ⬝ᵥ (b r).1)]
    nlinarith [mul_nonneg M0 (sq_nonneg t)]
  -- and what is lost then
  have h4 : ENNReal.ofReal (D.Y * √N / 8) * I ≤ ENNReal.ofReal (3 / 2) * ∫⁻ w, bel (b r) w * lostR D nx σ N 0 w r := by
    have e1 : D.Y * √N / 2 = D.Y * √N / 8 + 3 * (D.Y * √N) / 8 := by ring
    rw [e1, ENNReal.ofReal_add (by positivity) (by positivity), add_mul] at key
    have e2 : D.Y ^ 2 / 8 * (D.Q * (spr (b r))⁻¹).trace + D.Y * √N / 4 ≤ 3 * (D.Y * √N) / 8 := by nlinarith [mul_le_mul_of_nonneg_left big hY.le]
    exact ENNReal.le_of_add_le_add_right (ENNReal.mul_ne_top ENNReal.ofReal_ne_top I1) (key.trans (add_le_add le_rfl (mul_le_mul_left (ENNReal.ofReal_le_ofReal e2) _)))
  have h5 := mul_le_mul_right ((mul_le_mul_right low _).trans h4) (ENNReal.ofReal (2 / 3))
  rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by norm_num), ← mul_assoc (ENNReal.ofReal _), ← ENNReal.ofReal_mul (by norm_num), show (2 / 3 : ℝ) * (3 / 2) = 1 by norm_num, ENNReal.ofReal_one, one_mul] at h5
  refine le_trans (le_of_eq ?_) h5
  congr 1; rw [ht, ← v2]; field_simp; norm_num
end Lone

/-! ### Every direction kicked: still a log -/

lemma sum_two (n : ℕ) : ∀ t : ℕ, ∑ i ∈ range n, 1 / ((t : ℝ) + i + 2) ^ 2 ≤ 1 / ((t : ℝ) + 1) := by
  induction n with
  | zero => intro t; simp only [range_zero, sum_empty]; positivity
  | succ n ih =>
    intro t
    have h1 := ih (t + 1)
    rw [sum_range_succ']
    have e : ∑ i ∈ range n, 1 / ((t : ℝ) + ((i + 1 : ℕ) : ℝ) + 2) ^ 2 = ∑ i ∈ range n, 1 / (((t + 1 : ℕ) : ℝ) + i + 2) ^ 2 := sum_congr rfl fun i _ => by push_cast; ring
    rw [e]
    have h2 : 1 / ((t : ℝ) + ((0 : ℕ) : ℝ) + 2) ^ 2 + 1 / (((t + 1 : ℕ) : ℝ) + 1) ≤ 1 / (t + 1) := by
      push_cast
      rw [div_add_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
      have : (0 : ℝ) ≤ t := Nat.cast_nonneg t
      nlinarith [mul_nonneg this this]
    linarith

/-- **Any agent on any record loses a log**, whatever is kicked: `a` is free, `a = Y² d / A` with `A = 2 (m · E m + tr (E C)) + tr (Q W)` is near the best. -/
theorem floor_log (K : Keeps D nx b σ) {a : ℝ} (ha : 0 < a) (N : ℕ) (r : R) :
    ENNReal.ofReal (a * Fintype.card k * ∑ i ∈ range N, 1 / ((i : ℝ) + 1)) ≤ ENNReal.ofReal (1 + 2 * a ^ 2 / D.Y ^ 2) * (∫⁻ w, bel (b r) w * lostR D nx σ N 0 w r) +
      ENNReal.ofReal (a ^ 2 * (D.Q * (spr (b r))⁻¹).trace + a ^ 2 / (2 * D.Y ^ 2) * (∑ i ∈ range N, 1 / ((i : ℝ) + 1)) * (2 * sizes D (b r))) := by
  have hY := D.hY
  obtain ⟨g, hg⟩ := D.rows
  have sQ : D.Qᵀ = D.Q := Q_symm
  have hP : D.Q * D.E * D.Q = D.Q := by rw [QE, Matrix.one_mul]
  have H0 : (0 : ℝ) ≤ ∑ i ∈ range N, 1 / ((i : ℝ) + 1) := sum_nonneg fun _ _ => by positivity
  have key := floor_any (s := fun t => a / (t + 1)) (c := fun t => a ^ 2 / (2 * D.Y ^ 2) * (1 / (t + 1))) (C := a ^ 2 / (2 * D.Y ^ 2)) (ρ := 4) (A := fun w => 2 * size D w) K hg (v := fun i _ => D.Q *ᵥ g i) (fun i => measurable_const) (size_meas.const_mul _) (fun w => mul_nonneg zero_le_two (size_nn w)) (by norm_num) (fun w z => by
      have e1 : ∀ o, ∑ i, ((D.Q *ᵥ g i) ⬝ᵥ (z + D.κ o)) ^ 2 = (z ⬝ᵥ D.Q *ᵥ z + 2 * ((D.Q *ᵥ z) ⬝ᵥ D.κ o)) + D.κ o ⬝ᵥ D.Q *ᵥ D.κ o := fun o => by
        rw [ask_tells hg hP sQ, mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, move sQ z (D.κ o), dotProduct_comm (D.κ o) (D.Q *ᵥ z)]; ring
      have e2 : (lot fun o => D.κ o ⬝ᵥ D.Q *ᵥ D.κ o) = (D.Q * D.W).trace := by
        obtain ⟨H, h1, _⟩ := D.roots
        rw [QW_eq h1]; simp only [W_form, h1, root_form]
        simp only [lot, ← mul_sum]; rw [sum_comm]
      simp only [e1]
      rw [lot_add, lot_add, lot_const, lot_mul, lin_mean, e2]
      have e3 := form_nonneg D.hQ (z - 2 • (D.E *ᵥ w))
      have e4 : D.Q *ᵥ (D.E *ᵥ w) = w := by rw [mulVec_mulVec, QE, one_mulVec]
      have e5 : (D.E *ᵥ w) ⬝ᵥ D.Q *ᵥ z = w ⬝ᵥ z := by rw [move sQ, e4]
      have e6 := QW_nn (D := D)
      simp only [Body.short, size, mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, e4, e5] at e3 ⊢
      rw [dotProduct_comm z w, dotProduct_comm (D.E *ᵥ w) w] at *
      simp only [nsmul_eq_mul, Nat.cast_ofNat] at e3
      linarith) (fun t => by positivity) (fun _ => by positivity) (fun t => mul_le_of_le_one_right (by positivity) (by rw [div_le_one (by positivity)]; linarith [Nat.cast_nonneg (α := ℝ) t])) (fun t n => by
      have h1 := mul_le_mul_of_nonneg_left (sum_two n t) (sq_nonneg a)
      rw [mul_sum] at h1
      refine le_trans (le_of_eq (sum_congr rfl fun i _ => ?_)) (h1.trans (le_of_eq ?_))
      · push_cast; rw [div_pow]; ring
      · field_simp) N 0 r
  simp only [zero_add, ← hg, EQ, trace_one] at key
  have cost : ∑ i, (D.Q *ᵥ g i) ⬝ᵥ (spr (b r))⁻¹ *ᵥ (D.Q *ᵥ g i) = (D.Q * (spr (b r))⁻¹).trace := ask_cost hg hP sQ _
  have e0 : ∀ i, g i ⬝ᵥ D.Q *ᵥ g i = g i ⬝ᵥ D.Q *ᵥ g i := fun _ => rfl
  have e1 : ∑ i ∈ range N, a / ((i : ℝ) + 1) = a * ∑ i ∈ range N, 1 / ((i : ℝ) + 1) := by rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have e2 : ∑ i ∈ range N, (a / ((i : ℝ) + 1)) ^ 2 ≤ 2 * a ^ 2 := by
    rcases N with _ | N
    · simp; positivity
    · rw [sum_range_succ']
      have h1 := mul_le_mul_of_nonneg_left (sum_two N 0) (sq_nonneg a)
      rw [mul_sum] at h1
      have h2 : ∑ i ∈ range N, (a / (((i + 1 : ℕ) : ℝ) + 1)) ^ 2 ≤ a ^ 2 := by
        refine le_trans (le_of_eq (sum_congr rfl fun i _ => ?_)) (h1.trans (le_of_eq (by simp)))
        push_cast; rw [div_pow]; ring
      have h3 : (a / (((0 : ℕ) : ℝ) + 1)) ^ 2 = a ^ 2 := by simp
      linarith
  have trn : 0 ≤ (D.Q * (spr (b r))⁻¹).trace := by rw [← cost]; exact sum_nonneg fun i _ => form_nonneg (spr_pos _).inv _
  have s0 := sizes_nn (D := D) (b r)
  have al : ∫⁻ w, bel (b r) w * ENNReal.ofReal (2 * size D w) = ENNReal.ofReal (2 * sizes D (b r)) := by
    have : ∀ w, bel (b r) w * ENNReal.ofReal (2 * size D w) = ENNReal.ofReal 2 * (bel (b r) w * ENNReal.ofReal (size D w)) := fun w => by rw [ENNReal.ofReal_mul (by norm_num)]; ring
    simp only [this]; rw [int_mul _ (bel_meas _) size_meas.ennreal_ofReal, size_mean, ← ENNReal.ofReal_mul (by norm_num)]
  simp only [cost, lintegral_mul_const _ (bel_meas _), bel_one, one_mul, al, e1, ← mul_sum] at key
  rw [← ENNReal.ofReal_mul (by positivity), show a ^ 2 / (2 * D.Y ^ 2) * 4 = 2 * a ^ 2 / D.Y ^ 2 by field_simp; norm_num, add_assoc] at key
  refine le_trans (le_of_eq (by congr 1; ring)) (key.trans (add_le_add le_rfl ?_))
  rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal (add_le_add (mul_le_mul_of_nonneg_right ?_ trn) le_rfl)
  linarith

/-! ### The coins, with no axes and no shape of `Q` -/

section Closed
variable {P : Matrix k k ℝ} {m c J θ : ℝ} {τ : ℕ → St k → L → k → ℝ}

lemma half {M : Matrix k k ℝ} (sM : Mᵀ = M) (hM : ∀ x, 0 ≤ x ⬝ᵥ M *ᵥ x) (x y : k → ℝ) {s : ℝ} (hs : 0 < s) : 2 * (x ⬝ᵥ M *ᵥ y) ≤ s * (y ⬝ᵥ M *ᵥ y) + s⁻¹ * (x ⬝ᵥ M *ᵥ x) := by
  have h1 := hM (s • y - x)
  have h2 : y ⬝ᵥ M *ᵥ x = x ⬝ᵥ M *ᵥ y := by rw [move sM, dotProduct_comm]
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, h2] at h1
  have h3 : s * (y ⬝ᵥ M *ᵥ y) + s⁻¹ * (x ⬝ᵥ M *ᵥ x) = s⁻¹ * (s * (s * (y ⬝ᵥ M *ᵥ y)) + x ⬝ᵥ M *ᵥ x) := by field_simp
  rw [h3, inv_mul_eq_div, le_div_iff₀ hs]; linarith

/-- What is left of a form that is worth `s` in the dark and `c` elsewhere. -/
lemma tr_dark (h : Dark D P m) {A : Matrix k k ℝ} (hA : A.PosDef) {s c : ℝ} (hs : 0 < s) (hc : 0 < c)
    (big : ∀ x, s * ((D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) + c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ A *ᵥ x) : (D.E * A⁻¹).trace ≤ m / s + (Fintype.card k - m) / c := by
  obtain ⟨g, hg⟩ := D.rows
  have sR : (D.Q - P)ᵀ = D.Q - P := by rw [transpose_sub, Q_symm, h.symm]
  have nR : ∀ x, 0 ≤ x ⬝ᵥ (D.Q - P) *ᵥ x := fun x => by have := dark_le h.proj h.symm x; rw [sub_mulVec, dotProduct_sub]; linarith
  have one : ∀ e : k → ℝ, e ⬝ᵥ A⁻¹ *ᵥ e ≤ s⁻¹ * (e ⬝ᵥ P *ᵥ e) + c⁻¹ * (e ⬝ᵥ (D.Q - P) *ᵥ e) := fun e => by
    set x := A⁻¹ *ᵥ e with hx
    have h1 : A *ᵥ x = e := by rw [hx, mulVec_mulVec, mul_nonsing_inv _ hA.det_pos.ne'.isUnit, one_mulVec]
    have h2 := big x
    rw [h1, dotProduct_comm x e] at h2
    have h3 := half h.symm (dark_nn h) e (D.E *ᵥ x) hs
    have h4 := half sR nR e (D.E *ᵥ x) hc
    have h5 : D.Q *ᵥ (D.E *ᵥ x) = x := by rw [mulVec_mulVec, QE, one_mulVec]
    have h6 : (D.E *ᵥ x) ⬝ᵥ x = x ⬝ᵥ D.E *ᵥ x := dotProduct_comm _ _
    rw [sub_mulVec, dotProduct_sub, h5, dotProduct_sub, h6] at h4
    linarith
  rw [hg]
  refine (sum_le_sum fun i _ => one (g i)).trans (le_of_eq ?_)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← hg, ← hg, Matrix.mul_sub, trace_sub, EQ, trace_one, h.many]
  ring

/-- The two parts of what the worlds may lose. -/
lemma owes_sum [Nonempty k] (hJ : 0 ≤ J) (hθ : 0 < θ) (h : St k) (N : ℕ) : ∫⁻ w, bel h w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) ≤
    ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2)) * (∑ s ∈ range N, ∫⁻ w, bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace) + ENNReal.ofReal (9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h * (1 + Real.log N)) := by
  have hY := D.hY
  have m1 : ∀ s : ℕ, Measurable fun w => ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace := fun s => (tell_meas _).ennreal_ofReal
  have s0 := sizes_nn (D := D) h
  set q := 9 / 8 * (1 + 1 / θ) * Fintype.card k * J with hq
  have q0 : 0 ≤ q := by positivity
  have tn : ∀ (s : ℕ) w, 0 ≤ (D.E * (D.seen (s + 1) w)⁻¹).trace := fun s w => by
    obtain ⟨g, hg⟩ := D.rows
    rw [hg]; exact sum_nonneg fun i _ => form_nonneg (D.seen_pos (by positivity) w).inv _
  have e : ∀ s : ℕ, ∫⁻ w, bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) = ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2)) * (∫⁻ w, bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace) + ENNReal.ofReal (q * sizes D h * (1 / ((s : ℝ) + 1))) := fun s => by
    have e1 : ∀ w, bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) = ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2)) * (bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace) + ENNReal.ofReal (q * (1 / ((s : ℝ) + 1))) * (bel h w * ENNReal.ofReal (size D w)) := fun w => by
      have := size_nn (D := D) w
      rw [owes, ENNReal.ofReal_add (mul_nonneg (by positivity) (tn s w)) (by positivity), ENNReal.ofReal_mul (by positivity), show 9 / 8 * (1 + 1 / θ) * (Fintype.card k : ℝ) * J * size D w / ((s : ℝ) + 1) = q * (1 / ((s : ℝ) + 1)) * size D w by rw [hq]; ring, ENNReal.ofReal_mul (p := q * (1 / ((s : ℝ) + 1))) (by positivity)]
      ring
    have m2 : Measurable fun w => bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace := (bel_meas h).mul (m1 s)
    simp only [e1]
    rw [lintegral_add_left (m2.const_mul _), int_mul _ (bel_meas h) (m1 s), int_mul _ (bel_meas h) size_meas.ennreal_ofReal, size_mean, ← ENNReal.ofReal_mul (by positivity)]
    congr 2; ring
  have e0 : ∫⁻ w, bel h w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) = ∑ s ∈ range N, ∫⁻ w, bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) := by
    have m3 : ∀ s ∈ range N, Measurable fun w => bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) := fun s _ => (bel_meas h).mul (owes_meas _ _ _)
    rw [← lintegral_finsetSum _ m3]
    exact lintegral_congr fun w => mul_sum _ _ _
  rw [e0]
  simp only [e]
  rw [sum_add_distrib, ← mul_sum]
  refine add_le_add le_rfl ?_
  rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, ← mul_sum]
  exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (sum_inv N) (by positivity))

/-- **`3 Y √N` a dark direction and a log for the others**, for any `Fair` agent: any `Q`, any kicks, any mean in the prior, no axes. `c`: the least the kicks tell in the others, in the measure of `Q`. -/
theorem fair_dark [Nonempty k] (hJ : Mild D J) (hθ : 0 < θ) (hσ : ∀ t l, Measurable fun h => τ t h l) (hf : D.Fair τ) (h : Dark D P m) (hc : 0 < c) (m0 : 0 ≤ m) (m1 : m ≤ Fintype.card k)
    (lit : ∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ D.W *ᵥ x) (h₀ : St k) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost τ N 0 w h₀ ≤ ENNReal.ofReal ((1 + θ) * (3 * D.Y * m * √N + 4 * D.Y ^ 2 * (Fintype.card k - m) / c * (1 + Real.log N))) + ENNReal.ofReal (9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h₀ * (1 + Real.log N)) := by
  have hY := D.hY
  refine (fair_tight hJ hθ hσ hf h₀ N).trans ((owes_sum (by linarith [hJ.1]) hθ h₀ N).trans (add_le_add ?_ le_rfl))
  have dm : 0 ≤ (Fintype.card k : ℝ) - m := by linarith
  have h8 : 0 < √(8 : ℝ) := Real.sqrt_pos.2 (by norm_num)
  have one : ∀ s ∈ range N, ∫⁻ w, bel h₀ w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace ≤ ENNReal.ofReal (m / (√8 * D.Y) * (1 / √((s : ℝ) + 1)) + (Fintype.card k - m) / c * (1 / ((s : ℝ) + 1))) := fun s _ => by
    have hT : (0 : ℝ) < s + 1 := by positivity
    refine (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _).trans (le_of_eq (by rw [lintegral_mul_const _ (bel_meas _), bel_one, one_mul]))
    refine (tr_dark h (D.seen_pos hT w) (s := √(8 * ((s : ℝ) + 1)) * D.Y) (c := (s + 1) * c) (by positivity) (by positivity) fun x => ?_).trans (le_of_eq ?_)
    · rw [D.seen_form]
      have h1 := mul_le_mul_of_nonneg_left (lit x) hT.le
      have h2 := dark_le h.proj h.symm (D.E *ᵥ x)
      rw [show D.Q *ᵥ (D.E *ᵥ x) = x by rw [mulVec_mulVec, QE, one_mulVec], dotProduct_comm _ x] at h2
      have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ √(8 * ((s : ℝ) + 1)) * D.Y)
      have h4 := mul_nonneg hT.le (sq_nonneg (x ⬝ᵥ D.E *ᵥ w))
      linarith
    · rw [Real.sqrt_mul (by norm_num)]; field_simp
  refine (mul_le_mul_right (sum_le_sum one) _).trans ?_
  rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [sum_add_distrib, ← mul_sum, ← mul_sum]
  have a1 := mul_le_mul_of_nonneg_left (sum_root N) (by positivity : 0 ≤ m / (√8 * D.Y))
  have a2 := mul_le_mul_of_nonneg_left (sum_inv N) (by positivity : 0 ≤ (Fintype.card k - m) / c)
  have a3 : 8 / √(8 : ℝ) ≤ 3 := by
    rw [div_le_iff₀ h8]; have := Real.sq_sqrt (show (0 : ℝ) ≤ 8 by norm_num); nlinarith
  have a4 := mul_le_mul_of_nonneg_right a3 (by positivity : 0 ≤ D.Y * m * √N)
  calc _ ≤ 4 * ((1 + θ) * D.Y ^ 2) * (m / (√8 * D.Y) * (2 * √N) + (Fintype.card k - m) / c * (1 + Real.log N)) := mul_le_mul_of_nonneg_left (add_le_add a1 a2) (by positivity)
    _ = (1 + θ) * (8 / √8 * (D.Y * m * √N) + 4 * D.Y ^ 2 * (Fintype.card k - m) / c * (1 + Real.log N)) := by field_simp; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (by positivity)

/-- **Where two or more directions are dark no agent on any record beats a `Fair` one by more than `6 (1 + θ) m / (m - 1)` and a log**, in the mean over the prior: no `N`, `d`, `Y`, `Q` or kicks in the factor. -/
theorem beside_any [Nonempty k] (K : Keeps D nx b σ) (hJ : Mild D J) (hθ : 0 < θ) (hσ : ∀ t l, Measurable fun h => τ t h l) (hf : D.Fair τ) (h : Dark D P m) (hc : 0 < c) (two : 1 < m) (m1 : m ≤ Fintype.card k)
    (lit : ∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ D.W *ᵥ x) (r : R) (N : ℕ) :
    ∫⁻ w, bel (b r) w * D.lost τ N 0 w (b r) ≤ ENNReal.ofReal (6 * (1 + θ) * m / (m - 1)) * (∫⁻ w, bel (b r) w * lostR D nx σ N 0 w r) +
      ENNReal.ofReal (3 * (1 + θ) * m / (m - 1) * (D.Y ^ 2 / 2 * (D.Q * (spr (b r))⁻¹).trace) + ((1 + θ) * (4 * D.Y ^ 2 * (Fintype.card k - m) / c) + 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D (b r)) * (1 + Real.log N)) := by
  have hY := D.hY
  have d0 : 0 < m - 1 := by linarith
  have lg : 0 ≤ 1 + Real.log N := by rcases Nat.eq_zero_or_pos N with e | e
                                     · subst e; simp
                                     · have := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast e); linarith
  have trn : 0 ≤ (D.Q * (spr (b r))⁻¹).trace := by
    obtain ⟨H, _, e⟩ := Belief.exists_factor D.hQ
    rw [e, tr_form]; exact sum_nonneg fun i _ => form_nonneg (spr_pos _).inv _
  have s0 := sizes_nn (D := D) (b r)
  have J0 : 0 ≤ J := by linarith [hJ.1]
  have dm : 0 ≤ (Fintype.card k : ℝ) - m := by linarith
  have lo := mul_le_mul_right (floor_open K h N r) (ENNReal.ofReal (3 * (1 + θ) * m / (m - 1)))
  rw [← ENNReal.ofReal_mul (by positivity), mul_add (ENNReal.ofReal _), ← ENNReal.ofReal_mul (by positivity), ← mul_assoc (ENNReal.ofReal _), show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by positivity)] at lo
  have e1 : 3 * (1 + θ) * m / (m - 1) * ((m - 1) * D.Y * √N) = (1 + θ) * (3 * D.Y * m * √N) := by field_simp
  rw [e1] at lo
  refine (fair_dark hJ hθ hσ hf h hc (by linarith) m1 lit (b r) N).trans ?_
  rw [mul_add, ENNReal.ofReal_add (by positivity) (by positivity), add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine (add_le_add lo le_rfl).trans (le_of_eq ?_)
  rw [add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 2 <;> ring_nf
end Closed

/-! ### Every body has such directions -/

section Axes

/-- **Axes that `Q` and the kicks share**, for any body: `p i · E p j` is one or nought, and `m i` is what the kicks tell of the `i`-th. -/
theorem axes (D : Body k O) : ∃ (A : Matrix k k ℝ) (m : k → ℝ), (∀ i, 0 ≤ m i) ∧ Aᵀ * A = D.Q ∧ A * D.E * Aᵀ = 1 ∧ ∀ x, x ⬝ᵥ D.W *ᵥ x = ∑ i, m i * ((A *ᵥ (D.E *ᵥ x)) i) ^ 2 := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have e1 : Hᵀ * (H * D.E) = 1 := by rw [← Matrix.mul_assoc, ← h1, QE]
  have e2 : H * D.E * Hᵀ = 1 := mul_eq_one_comm.1 e1
  have hM : (H * D.W * Hᵀ).PosSemidef := by
    refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_mul, transpose_mul, transpose_transpose, D.W_symm, Matrix.mul_assoc]
    · rw [star_trivial, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]; exact W_nn _
  set U : Matrix k k ℝ := (hM.isHermitian.eigenvectorUnitary).1 with hU
  have u1 : Uᵀ * U = 1 := by have := (mem_unitaryGroup_iff'.1 hM.isHermitian.eigenvectorUnitary.2); rwa [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] at this
  have u2 : U * Uᵀ = 1 := mul_eq_one_comm.1 u1
  set m := hM.isHermitian.eigenvalues with hm
  have spec : H * D.W * Hᵀ = U * diagonal m * Uᵀ := by
    have h := hM.isHermitian.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at h
    rw [h, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]; rfl
  refine ⟨Uᵀ * H, m, fun i => hM.eigenvalues_nonneg i, ?_, ?_, fun x => ?_⟩
  · rw [transpose_mul, transpose_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc U, u2, Matrix.one_mul, h1]
  · rw [transpose_mul, transpose_transpose, Matrix.mul_assoc Uᵀ, Matrix.mul_assoc Uᵀ, ← Matrix.mul_assoc (H * D.E), e2, Matrix.one_mul, u1]
  · have e3 : Hᵀ *ᵥ (H *ᵥ (D.E *ᵥ x)) = x := by rw [mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc, e1, one_mulVec]
    set y := H *ᵥ (D.E *ᵥ x) with hy
    have e4 : (Uᵀ * H) *ᵥ (D.E *ᵥ x) = Uᵀ *ᵥ y := by rw [← mulVec_mulVec]
    rw [e4]
    calc _ = y ⬝ᵥ (H * D.W * Hᵀ) *ᵥ y := by rw [← mulVec_mulVec, ← mulVec_mulVec, e3, dotProduct_mulVec y H, ← mulVec_transpose, e3]
      _ = _ := by
        rw [spec, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec y U, ← mulVec_transpose, dotProduct]
        exact sum_congr rfl fun i _ => by rw [mulVec_diagonal]; ring

lemma dia_form (A : Matrix k k ℝ) (c x : k → ℝ) : x ⬝ᵥ (Aᵀ * diagonal c * A) *ᵥ x = ∑ i, c i * ((A *ᵥ x) i) ^ 2 := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x, vecMul_transpose, dotProduct]
  exact sum_congr rfl fun i _ => by rw [mulVec_diagonal]; ring

/-- **Every body has its dark directions**, some whole number of them, and in all others the kicks tell at least `c`. One dark direction is a line. -/
theorem every_body (D : Body k O) : ∃ (m : ℕ) (P : Matrix k k ℝ) (c : ℝ), m ≤ Fintype.card k ∧ 0 < c ∧ Dark D P m ∧ (∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ D.W *ᵥ x) ∧
    (m = 1 → ∃ p, P = vecMulVec p p ∧ p ⬝ᵥ D.E *ᵥ p = 1 ∧ ∀ o, p ⬝ᵥ D.κ o = 0) := by
  classical
  obtain ⟨A, l, l0, hQ, hE, hW⟩ := axes D
  set B := univ.filter fun i => l i = 0 with hB
  set χ : k → ℝ := fun i => if l i = 0 then 1 else 0 with hχ
  have χ2 : diagonal χ * diagonal χ = diagonal χ := by rw [diagonal_mul_diagonal]; congr 1; funext i; simp only [hχ]; split_ifs <;> simp
  have calm : ∀ i, l i = 0 → ∀ o, A i ⬝ᵥ D.κ o = 0 := fun i hi o => by
    have h1 := hW (A i)
    have h2 : ∀ j, (A *ᵥ (D.E *ᵥ A i)) j = if j = i then 1 else 0 := fun j => by
      have := congrFun (congrFun hE j) i
      rw [Matrix.mul_assoc, Matrix.mul_apply, Matrix.one_apply] at this
      rw [← this]; rfl
    simp only [h2] at h1
    rw [sum_eq_zero fun j _ => by split_ifs with e <;> simp [e, hi], W_form] at h1
    have n0 : (0 : ℝ) < Fintype.card O := by exact_mod_cast Fintype.card_pos
    have h3 := (sum_eq_zero_iff_of_nonneg fun o _ => by positivity).1 (show ∑ o, 1 / (Fintype.card O : ℝ) * (A i ⬝ᵥ D.κ o) ^ 2 = 0 from h1) o (mem_univ o)
    exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 h3).resolve_left (by positivity))
  have hP : Dark D (Aᵀ * diagonal χ * A) (B.card : ℝ) := by
    refine ⟨?_, ?_, fun o => ?_, ?_⟩
    · rw [transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose, Matrix.mul_assoc]
    · calc _ = Aᵀ * diagonal χ * (A * D.E * Aᵀ) * diagonal χ * A := by simp only [Matrix.mul_assoc]
        _ = Aᵀ * (diagonal χ * diagonal χ) * A := by rw [hE]; simp only [Matrix.mul_assoc, Matrix.one_mul]
        _ = _ := by rw [χ2]
    · rw [← mulVec_mulVec, ← mulVec_mulVec]
      have : diagonal χ *ᵥ (A *ᵥ D.κ o) = 0 := by
        funext i; rw [mulVec_diagonal]; simp only [hχ]
        split_ifs with hi
        · rw [show (A *ᵥ D.κ o) i = A i ⬝ᵥ D.κ o from rfl, calm i hi o]; simp
        · simp
      rw [this, mulVec_zero]
    · rw [trace_mul_comm, Matrix.mul_assoc, Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc, hE, Matrix.mul_one, trace_diagonal, hB]
      simp [hχ]
  have e1 : ∀ x, x ⬝ᵥ D.E *ᵥ x = ∑ i, ((A *ᵥ (D.E *ᵥ x)) i) ^ 2 := fun x => by
    have h1 := root_form A (D.E *ᵥ x)
    rw [hQ, mulVec_mulVec x, QE, one_mulVec, dotProduct_comm] at h1; exact h1
  refine ⟨B.card, Aᵀ * diagonal χ * A, (∑ i ∈ univ.filter fun i => l i ≠ 0, (l i)⁻¹ + 1)⁻¹, card_le_univ _, ?_, hP, fun x => ?_, fun one => ?_⟩
  · have : 0 ≤ ∑ i ∈ univ.filter fun i => l i ≠ 0, (l i)⁻¹ := sum_nonneg fun i _ => inv_nonneg.2 (l0 i)
    positivity
  · rw [hW, e1, dia_form, ← sum_sub_distrib, mul_sum]
    refine sum_le_sum fun i _ => ?_
    simp only [hχ]
    split_ifs with hi
    · rw [hi]; simp
    · rw [zero_mul, sub_zero]
      refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
      have pi : 0 < l i := lt_of_le_of_ne (l0 i) (Ne.symm hi)
      have h1 : (l i)⁻¹ ≤ ∑ i ∈ univ.filter fun i => l i ≠ 0, (l i)⁻¹ := single_le_sum (f := fun i => (l i)⁻¹) (fun i _ => inv_nonneg.2 (l0 i)) (by simp [hi])
      have h0 := inv_pos.2 pi
      exact (inv_le_comm₀ (by linarith) pi).2 (by linarith)
  · obtain ⟨i, hi⟩ := card_eq_one.1 one
    have hi0 : l i = 0 := by have : i ∈ B := by rw [hi]; exact mem_singleton_self i
                             simpa [hB] using this
    have hχi : χ = fun j => if j = i then 1 else 0 := by
      funext j; simp only [hχ]
      have h1 : j ∈ B ↔ j = i := by rw [hi, mem_singleton]
      have h2 : l j = 0 ↔ j = i := by rw [← h1, hB]; simp
      simp only [h2]
    refine ⟨A i, ?_, ?_, calm i hi0⟩
    · ext a c
      rw [Matrix.mul_apply, vecMulVec_apply]
      simp [hχi, Matrix.mul_apply, diagonal_apply]
    · have := congrFun (congrFun hE i) i
      rw [Matrix.mul_assoc, Matrix.mul_apply, one_apply_eq] at this
      rw [← this]; rfl
end Axes

/-! ### The coins with one dark direction, on any axes -/

section LoneUp
variable {p : k → ℝ} {c J θ : ℝ} {τ : ℕ → St k → L → k → ℝ}

/-- What act `T` may lose with one dark direction, in the world `w`. -/
lemma lone_tr [Nonempty k] (h1 : p ⬝ᵥ D.E *ᵥ p = 1) (h2 : ∀ o, p ⬝ᵥ D.κ o = 0) (hc : 0 < c) (lit : ∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (p ⬝ᵥ D.E *ᵥ x) ^ 2) ≤ x ⬝ᵥ D.W *ᵥ x) {T : ℝ} (hT : 0 < T) (w : k → ℝ) :
    (D.E * (D.seen T w)⁻¹).trace ≤ (1 + 2 / c * (w ⬝ᵥ D.E *ᵥ w)) * (1 / (√(8 * T) * D.Y + T * ((D.E *ᵥ p) ⬝ᵥ w) ^ 2)) + (Fintype.card k - 1) * (2 / (c * T)) := by
  have hY := D.hY
  have h := dark_one h1 h2
  set P := vecMulVec p p with hP
  set q := w ⬝ᵥ D.E *ᵥ w with hq
  have q0 : 0 ≤ q := form_nonneg D.E_pos w
  set b := √(8 * T) * D.Y with hb
  have b0 : 0 < b := by positivity
  set α := (D.E *ᵥ p) ⬝ᵥ w with hα
  have αe : p ⬝ᵥ D.E *ᵥ w = α := move D.E_symm _ _
  set η := c / (c + 2 * q) with hη
  have hη0 : 0 < η := by positivity
  have hη1 : η ≤ 1 := by rw [hη, div_le_one (by positivity)]; linarith
  have sR : (D.Q - P)ᵀ = D.Q - P := by rw [transpose_sub, Q_symm, h.symm]
  have nR : ∀ x, 0 ≤ x ⬝ᵥ (D.Q - P) *ᵥ x := fun x => by have := dark_le h.proj h.symm x; rw [sub_mulVec, dotProduct_sub]; linarith
  refine (tr_dark h (D.seen_pos hT w) (s := b + T * (η * α ^ 2)) (c := c * T / 2) (by positivity) (by positivity) fun x => ?_).trans ?_
  · rw [D.seen_form, ← hb, one_form]
    set y := D.E *ᵥ x with hy
    set A := p ⬝ᵥ y with hA
    have e1 : D.Q *ᵥ y = x := by rw [hy, mulVec_mulVec, QE, one_mulVec]
    have e2 : D.Q *ᵥ (D.E *ᵥ w) = w := by rw [mulVec_mulVec, QE, one_mulVec]
    set r := x ⬝ᵥ y - A ^ 2 with hr
    have rr : ∀ s : ℝ, 0 ≤ s ^ 2 * r - 2 * s * (x ⬝ᵥ D.E *ᵥ w - A * α) + (q - α ^ 2) := fun s => by
      have := nR (s • y - D.E *ᵥ w)
      rw [sub_mulVec, dotProduct_sub, one_form] at this
      simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, e1, e2] at this
      have e3 : (D.E *ᵥ w) ⬝ᵥ x = x ⬝ᵥ D.E *ᵥ w := dotProduct_comm _ _
      have e4 : y ⬝ᵥ w = x ⬝ᵥ D.E *ᵥ w := (move D.E_symm _ _).symm
      have e5 : (D.E *ᵥ w) ⬝ᵥ w = q := dotProduct_comm _ _
      rw [e3, e4, e5, αe, dotProduct_comm y x] at this
      rw [hr]; linarith
    set B := x ⬝ᵥ D.E *ᵥ w - A * α with hB
    have e3 : x ⬝ᵥ D.E *ᵥ w = A * α + B := by rw [hB]; ring
    have r0 : 0 ≤ r := by have := nR y; rw [sub_mulVec, dotProduct_sub, one_form, e1, dotProduct_comm y x] at this; exact this
    -- the kicks' half pays for what the other directions may hide
    have main : η * α ^ 2 * A ^ 2 ≤ (A * α + B) ^ 2 + c / 2 * r := by
      have g1 : 0 ≤ 2 * q * (A * α + B) ^ 2 + 2 * c * (A * α + B) * B + c ^ 2 / 2 * r := by
        by_cases e0 : A * α + B = 0
        · rw [e0]; have : 0 ≤ c ^ 2 / 2 * r := by positivity
          linarith
        · -- the square in `s` at `- c / (2 (A α + B))`
          have g2 := rr (-(c / (2 * (A * α + B))))
          have g3 := mul_nonneg (by positivity : 0 ≤ 2 * (A * α + B) ^ 2) g2
          have g4 : 2 * (A * α + B) ^ 2 * ((-(c / (2 * (A * α + B)))) ^ 2 * r - 2 * -(c / (2 * (A * α + B))) * B + (q - α ^ 2)) = 2 * (q - α ^ 2) * (A * α + B) ^ 2 + 2 * c * (A * α + B) * B + c ^ 2 / 2 * r := by field_simp; ring
          rw [g4] at g3
          nlinarith [mul_nonneg (sq_nonneg α) (sq_nonneg (A * α + B))]
      have g2 : B ^ 2 ≤ r * q := by
        rcases r0.eq_or_lt with z | z
        · by_cases B0 : B = 0
          · rw [B0, ← z]; simp
          · have g3 := rr ((q + 1) / B)
            rw [← z, show 2 * ((q + 1) / B) * B = 2 * (q + 1) by field_simp] at g3
            nlinarith [sq_nonneg α]
        · have g3 := mul_nonneg z.le (rr (B / r))
          have g4 : r * ((B / r) ^ 2 * r - 2 * (B / r) * B + (q - α ^ 2)) = r * (q - α ^ 2) - B ^ 2 := by field_simp; ring
          rw [g4] at g3; nlinarith [mul_nonneg z.le (sq_nonneg α)]
      have g3 := mul_le_mul_of_nonneg_left g2 hc.le
      rw [hη, div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
      nlinarith
    have g5 := mul_le_mul_of_nonneg_left main hT.le
    have g6 := mul_le_mul_of_nonneg_left (lit x) hT.le
    have g7 := mul_nonneg b0.le r0
    rw [e3]; rw [← hy, ← hA, ← hr] at g6
    nlinarith
  · have e1 : (Fintype.card k - 1 : ℝ) / (c * T / 2) = (Fintype.card k - 1) * (2 / (c * T)) := by field_simp
    rw [e1]
    refine add_le_add ?_ le_rfl
    have e2 : 1 + 2 / c * q = η⁻¹ := by rw [hη]; field_simp
    rw [e2, ← one_div, div_mul_div_comm, one_mul, div_le_div_iff₀ (by positivity) (by positivity)]
    have := mul_le_mul_of_nonneg_right hη1 b0.le
    nlinarith

/-- **`N^(1/4)` for the coins with one dark direction**, whichever it is, for any `Q`: against `floor_lone`, the same `Y^(3/2) N^(1/4)` over the spread there. -/
theorem fair_lone_any [Nonempty k] (hJ : Mild D J) (hθ : 0 < θ) (hσ : ∀ t l, Measurable fun h => τ t h l) (hf : D.Fair τ) (h1 : p ⬝ᵥ D.E *ᵥ p = 1) (h2 : ∀ o, p ⬝ᵥ D.κ o = 0) (hc : 0 < c)
    (lit : ∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (p ⬝ᵥ D.E *ᵥ x) ^ 2) ≤ x ⬝ᵥ D.W *ᵥ x) (h₀ : St k) (hμ : h₀.1 = 0) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost τ N 0 w h₀ ≤
      ENNReal.ofReal ((1 + θ) * (230 * (1 + 4 * (Fintype.card k + 1) / c * (D.E * spr h₀).trace) * (D.Y * √D.Y) / √((D.E *ᵥ p) ⬝ᵥ spr h₀ *ᵥ (D.E *ᵥ p)) * √√N + 8 * D.Y ^ 2 * (Fintype.card k - 1) / c * (1 + Real.log N))) +
      ENNReal.ofReal (9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h₀ * (1 + Real.log N)) := by
  have hY := D.hY
  refine (fair_tight hJ hθ hσ hf h₀ N).trans ((owes_sum (by linarith [hJ.1]) hθ h₀ N).trans (add_le_add ?_ le_rfl))
  have hd : (1 : ℝ) ≤ Fintype.card k := by exact_mod_cast Fintype.card_pos
  set d := (Fintype.card k : ℝ) with hdd
  have d1 : 0 ≤ d - 1 := by linarith
  set x := D.E *ᵥ p with hx
  have xp : x ≠ 0 := fun e => by rw [e, dotProduct_zero] at h1; exact zero_ne_one h1
  set S := x ⬝ᵥ spr h₀ *ᵥ x with hS
  have S0 : 0 < S := by simpa only [star_trivial] using (spr_pos h₀).dotProduct_mulVec_pos xp
  have σ0 : 0 < √S := Real.sqrt_pos.2 S0
  have tr0 := tr_nn (D := D) h₀
  set tr := (D.E * spr h₀).trace with htr
  set G := 1 + 4 * (d + 1) / c * tr with hG
  have G0 : 0 < G := by positivity
  have Sw : x ⬝ᵥ spr (wide h₀) *ᵥ x = (1 + 1 / d) * S := by rw [wide_spr, smul_mulVec, dotProduct_smul, smul_eq_mul]
  have wS : √S ≤ √(x ⬝ᵥ spr (wide h₀) *ᵥ x) := Real.sqrt_le_sqrt (by rw [Sw]; have : 0 ≤ 1 / d * S := by positivity
                                                                     linarith)
  have one : ∀ s ∈ range N, ∫⁻ w, bel h₀ w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace ≤ ENNReal.ofReal (2 * G * (12 * 23 / (48 * 4 * (√D.Y * √1 * √S)) * 5) * (1 / √√((s : ℝ) + 1) ^ 3) + (d - 1) * (2 / c) * (1 / ((s : ℝ) + 1))) := fun s _ => by
    have hT : (0 : ℝ) < s + 1 := by positivity
    set A := √(8 * ((s : ℝ) + 1)) * D.Y with hA
    have A0 : 0 < A := by positivity
    set f : (k → ℝ) → ℝ := fun w => 1 / (A + (s + 1) * (x ⬝ᵥ w) ^ 2) with hf
    have f0 : ∀ w, 0 ≤ f w := fun w => by simp only [hf]; positivity
    have mf : Measurable fun w => ENNReal.ofReal (f w) := by
      have : Measurable f := ((((meas_dot measurable_const measurable_id).pow_const 2).const_mul _).const_add _).const_div _
      exact this.ennreal_ofReal
    have pt : ∀ w, bel h₀ w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace ≤ ENNReal.ofReal (2 * G) * (bel (wide h₀) w * ENNReal.ofReal (f w)) + ENNReal.ofReal ((d - 1) * (2 / (c * (s + 1)))) * bel h₀ w := fun w => by
      set q := w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w with hq
      have q0 : 0 ≤ q := form_nonneg (spr_pos h₀).inv w
      have g1 := lone_tr h1 h2 hc lit hT w
      have g2 : 1 + 2 / c * (w ⬝ᵥ D.E *ᵥ w) ≤ G * Real.exp (q / (2 * (d + 1))) := by
        have g3 := out (D := D) h₀ D.hQ w
        have e1 : D.Q *ᵥ (D.E *ᵥ w) = w := by rw [mulVec_mulVec, QE, one_mulVec]
        rw [e1, dotProduct_comm _ w, EQ, Matrix.one_mul, ← htr, ← hq] at g3
        have g4 := line_exp (p := 1) (r := 2 / c * tr) (q := q) (n := 2 * (d + 1)) zero_le_one (by positivity) q0 (by positivity)
        have g5 := mul_le_mul_of_nonneg_left g3 (by positivity : 0 ≤ 2 / c)
        calc _ ≤ 1 + 2 / c * tr * q := by linarith
          _ ≤ _ := g4
          _ = _ := by rw [hG]; congr 1; ring
      have g6 := ENNReal.ofReal_le_ofReal (g1.trans (add_le_add (mul_le_mul_of_nonneg_right g2 (f0 w)) le_rfl))
      rw [ENNReal.ofReal_add (mul_nonneg (by positivity) (f0 w)) (by positivity), ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul G0.le] at g6
      have g7 := wide_bel h₀ hμ w
      calc _ ≤ bel h₀ w * _ := mul_le_mul_right g6 _
        _ = ENNReal.ofReal G * ENNReal.ofReal (f w) * (bel h₀ w * ENNReal.ofReal (Real.exp (q / (2 * (d + 1))))) + ENNReal.ofReal ((d - 1) * (2 / (c * (s + 1)))) * bel h₀ w := by ring
        _ ≤ ENNReal.ofReal G * ENNReal.ofReal (f w) * (ENNReal.ofReal 2 * bel (wide h₀) w) + _ := add_le_add (mul_le_mul_right g7 _) le_rfl
        _ = _ := by rw [ENNReal.ofReal_mul zero_le_two]; ring
    refine (lintegral_mono pt).trans ?_
    rw [lintegral_add_right _ ((bel_meas h₀).const_mul _), int_mul _ (bel_meas _) mf, lintegral_const_mul _ (bel_meas h₀), bel_one, mul_one]
    have g9 : 12 / (√(x ⬝ᵥ spr (wide h₀) *ᵥ x) * √(A * (s + 1))) ≤ 12 * 23 / (48 * 4 * (√D.Y * √1 * √S)) * 5 * (1 / √√((s : ℝ) + 1) ^ 3) := by
      have := peak_size hY one_pos σ0 wS s
      rwa [mul_one] at this
    have g8 := (peak_mean (wide h₀) x (by rw [Sw]; positivity) A0 hT).trans (ENNReal.ofReal_le_ofReal g9)
    refine (add_le_add (mul_le_mul_right g8 _) le_rfl).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
    congr 1; field_simp
  refine (mul_le_mul_right (sum_le_sum one) _).trans ?_
  rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [sum_add_distrib, ← mul_sum, ← mul_sum]
  have a1 := mul_le_mul_of_nonneg_left (sum_quarter N) (by positivity : 0 ≤ 2 * G * (12 * 23 / (48 * 4 * (√D.Y * √1 * √S)) * 5))
  have a2 := mul_le_mul_of_nonneg_left (sum_inv N) (by positivity : 0 ≤ (d - 1) * (2 / c))
  have yy : √D.Y ^ 2 = D.Y := Real.sq_sqrt hY.le
  have y0 : 0 < √D.Y := Real.sqrt_pos.2 hY
  refine (mul_le_mul_of_nonneg_left (add_le_add a1 a2) (by positivity)).trans (le_of_eq ?_)
  rw [Real.sqrt_one]
  have e : D.Y ^ 2 / √D.Y = D.Y * √D.Y := by rw [div_eq_iff y0.ne']; nlinarith
  calc _ = (1 + θ) * (230 * G * (D.Y ^ 2 / √D.Y) / √S * √√N + 8 * D.Y ^ 2 * (d - 1) / c * (1 + Real.log N)) := by field_simp; ring
    _ = _ := by rw [e]
end LoneUp

/-! ### What is lost, and what the coins aren't told -/

/-- **What an act falls short of is the whole of what one who is told is paid more for it**, in the mean over its kicks: the pay of the place come to, at the best place and at `a`. -/
theorem paid (D : Body k O) (w a : k → ℝ) : (lot fun o => (D.E *ᵥ w + D.κ o) ⬝ᵥ w - (D.E *ᵥ w + D.κ o) ⬝ᵥ D.Q *ᵥ (D.E *ᵥ w + D.κ o) / 2) - (lot fun o => (a + D.κ o) ⬝ᵥ w - (a + D.κ o) ⬝ᵥ D.Q *ᵥ (a + D.κ o) / 2) = D.short w a := by
  have e4 : D.Q *ᵥ (D.E *ᵥ w) = w := by rw [mulVec_mulVec, QE, one_mulVec]
  have h : ∀ b : k → ℝ, (lot fun o => (b + D.κ o) ⬝ᵥ w - (b + D.κ o) ⬝ᵥ D.Q *ᵥ (b + D.κ o) / 2) = (b ⬝ᵥ w - b ⬝ᵥ D.Q *ᵥ b / 2) + lot fun o => D.κ o ⬝ᵥ w - D.κ o ⬝ᵥ D.Q *ᵥ D.κ o / 2 := fun b => by
    have e : ∀ o, (b + D.κ o) ⬝ᵥ w - (b + D.κ o) ⬝ᵥ D.Q *ᵥ (b + D.κ o) / 2 = ((b ⬝ᵥ w - b ⬝ᵥ D.Q *ᵥ b / 2) + -1 * ((D.Q *ᵥ b) ⬝ᵥ D.κ o)) + (D.κ o ⬝ᵥ w - D.κ o ⬝ᵥ D.Q *ᵥ D.κ o / 2) := fun o => by
      simp only [mulVec_add, dotProduct_add, add_dotProduct]
      rw [move Q_symm b (D.κ o), dotProduct_comm (D.κ o) (D.Q *ᵥ b)]; ring
    simp only [e]; rw [lot_add, lot_add, lot_const, lot_mul, lin_mean]; ring
  rw [h, h, Body.short, mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, e4, move Q_symm (D.E *ᵥ w) a, e4, dotProduct_comm (D.E *ᵥ w) w, dotProduct_comm a w]
  ring

/-- **The coins know nothing of the kicks**, nor of `N`, nor how far off the pay is seen: two bodies with the one `Q` have the same. -/
theorem coin_same {O' : Type*} [Fintype O'] (D : Body k O) (D' : Body k O') (h : D.Q = D'.Q) : D.coin = D'.coin := by
  funext t s ε; simp only [Body.coin, Body.E, h]
end Floor
end Checks
end FullBeliefAny
end Bamdp

#print axioms Bamdp.FullBeliefAny.Checks.fair_tight
#print axioms Bamdp.FullBeliefAny.Checks.floor_any
#print axioms Bamdp.FullBeliefAny.Checks.floor_open
#print axioms Bamdp.FullBeliefAny.Checks.floor_near
#print axioms Bamdp.FullBeliefAny.Checks.floor_lone
#print axioms Bamdp.FullBeliefAny.Checks.floor_log
#print axioms Bamdp.FullBeliefAny.Checks.fair_dark
#print axioms Bamdp.FullBeliefAny.Checks.beside_any
#print axioms Bamdp.FullBeliefAny.Checks.every_body
#print axioms Bamdp.FullBeliefAny.Checks.fair_lone_any
#print axioms Bamdp.FullBeliefAny.Checks.paid
#print axioms Bamdp.FullBeliefAny.Checks.coin_same
