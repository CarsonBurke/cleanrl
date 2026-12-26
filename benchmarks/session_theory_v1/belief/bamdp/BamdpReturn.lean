import BamdpWriteRule

/-!
# A state that forgets goes back to what it believed at birth

The learner's own policy changes, so what a claim is about moves while it is being learnt. The filter for a thing that moves has two parts, a write and a drift. Here is what the drift does to a state that was born with claims `w0` and doubt `P0`: between writes `w` goes to `w0 + A (w - w0)` and `P` to `P0 - A (P0 - P) Aᵀ`. For a linear memory this is its decay, taken towards the state at birth and not towards zero. `A` may keep some directions and let others go; it is one state all the same.

* `still_right`: if the thing moves by `D ↦ A D + W`, with news `W` that has nothing to do with what was wrong and is as large as keeps the doubt at birth in place, then this is its doubt again. So drift adds nothing to the write rule that isn't Bayes in the linear sense.
* `idle_claim`, `idle_doubt`: after `k` steps without a write what was learnt is `A ^ k` of what it was, in claim and doubt.
* `never_more`: the doubt never exceeds that at birth, however long the life and whatever is written.
* `lasting`: along a direction that `A` keeps, claim and doubt stay as they are for ever. `fading`: along one that it shrinks by `ρ`, the claim goes back to that at birth as `ρ ^ k`, and the doubt as `ρ ^ (2 k)`.
* `hope_back`: so a way that was tried, found bad and left is claimed above `g` again, for ever, from some step on, if it was at birth. `tried_again`: for `0 < ρ < 1` just when `ρ ^ k * m < h - g`, with `h` the claim at birth and `m` what it had lost.
* `gone`: without fading (`ρ = 1`) it is never tried again, if it isn't now.

What it does not say.
* How `A` is found. It has to be learnt, from the same errors.
* That trying again is worth its price. For a fact that lasts each return is a loss, for one that moves it is what finds the change. Which it is, is for `A` to say, direction by direction.
* `A` is given before the errors are seen, and so are the keys.
* Not new: this is the Kalman filter for a stationary linear process, and exploring a restless arm again is known.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Return
open Matrix WriteRule Filter Topology
open scoped InnerProductSpace

variable {k E : Type*} [Fintype k] [DecidableEq k] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable (A P0 : Matrix k k ℝ) (w0 : k → ℝ)

/-- The claims after one step of drift. -/
def drift (w : k → ℝ) : k → ℝ := w0 + A *ᵥ (w - w0)

/-- The doubt after one step of drift. -/
def widen (P : Matrix k k ℝ) : Matrix k k ℝ := P0 - A * (P0 - P) * Aᵀ

/-- What was wrong, moved: `A D + W`. -/
def moved (D W : k → E) : k → E := fun i => ask (A i) D + W i

/-- **Drift keeps the doubt right.** -/
theorem still_right {P : Matrix k k ℝ} {D W : k → E} (hD : Doubt P D) (hW : Doubt (P0 - A * P0 * Aᵀ) W) (h : ∀ i j, ⟪D i, W j⟫_ℝ = 0) : Doubt (widen A P0 P) (moved A D W) := by
  intro i j
  have c1 : ⟪ask (A i) D, W j⟫_ℝ = 0 := by simp only [ask, sum_inner, real_inner_smul_left, h, mul_zero, Finset.sum_const_zero]
  have c2 : ⟪W i, ask (A j) D⟫_ℝ = 0 := by simp only [ask, inner_sum, real_inner_smul_right, real_inner_comm, h, mul_zero, Finset.sum_const_zero]
  have c3 : ⟪ask (A i) D, ask (A j) D⟫_ℝ = (A * P * Aᵀ) i j := by
    have sym : ∀ a b, P a b = P b a := fun a b => by rw [← hD a b, ← hD b a, real_inner_comm]
    have r : (A * P * Aᵀ) i j = ∑ l, (∑ a, A i a * P a l) * A j l := by simp only [Matrix.mul_apply, Matrix.transpose_apply]
    refine (ask_inner (fun l => A j l) D _).trans (Eq.trans (Finset.sum_congr rfl fun l _ => ?_) r.symm)
    refine (congrArg (A j l * ·) ((doubt_ask hD (fun a => A i a) l).trans ?_)).trans (mul_comm _ _)
    exact Finset.sum_congr rfl fun a _ => (congrArg (· * A i a) (sym l a)).trans (mul_comm _ _)
  have e : widen A P0 P = A * P * Aᵀ + (P0 - A * P0 * Aᵀ) := by rw [widen]; noncomm_ring
  rw [moved, moved, inner_add_left, inner_add_right, inner_add_right, c1, c2, c3, hW i j, e, Matrix.add_apply]; ring

theorem idle_claim (w : k → ℝ) (n : ℕ) : (drift A w0)^[n] w = w0 + (A ^ n) *ᵥ (w - w0) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', ih, drift, add_sub_cancel_left, mulVec_mulVec, ← pow_succ']

theorem idle_doubt (P : Matrix k k ℝ) (n : ℕ) : (widen A P0)^[n] P = P0 - A ^ n * (P0 - P) * (A ^ n)ᵀ := by
  induction n with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', ih, widen, sub_sub_cancel, pow_succ', transpose_mul]; noncomm_ring

/-- One step of a life: drift, then a write that takes `K` away from the doubt. -/
def after (K : ℕ → Matrix k k ℝ) : ℕ → Matrix k k ℝ
  | 0 => P0
  | n + 1 => widen A P0 (after K n) - K n

/-- **Never more in doubt than at birth.** -/
theorem never_more {K : ℕ → Matrix k k ℝ} (hK : ∀ n, (K n).PosSemidef) (n : ℕ) : (P0 - after A P0 K n).PosSemidef := by
  induction n with
  | zero => simpa [after] using PosSemidef.zero
  | succ n ih =>
    have e : P0 - after A P0 K (n + 1) = A * (P0 - after A P0 K n) * Aᵀ + K n := by rw [after, widen]; abel
    rw [e]; have := ih.mul_mul_conjTranspose_same A
    rw [conjTranspose_eq_transpose_of_trivial] at this; exact this.add (hK n)

lemma along_pow {x : k → ℝ} {ρ : ℝ} (hx : x ᵥ* A = ρ • x) (n : ℕ) : x ᵥ* A ^ n = ρ ^ n • x := by
  induction n with
  | zero => simp
  | succ n ih => rw [pow_succ, ← vecMul_vecMul, ih, smul_vecMul, hx, smul_smul, pow_succ]

/-- **A direction that fades** goes back to birth, claim and doubt. -/
theorem fading {x : k → ℝ} {ρ : ℝ} (hx : x ᵥ* A = ρ • x) (w : k → ℝ) (P : Matrix k k ℝ) (n : ℕ) :
    x ⬝ᵥ (drift A w0)^[n] w = x ⬝ᵥ w0 - ρ ^ n * (x ⬝ᵥ w0 - x ⬝ᵥ w) ∧ x ⬝ᵥ (widen A P0)^[n] P *ᵥ x = x ⬝ᵥ P0 *ᵥ x - ρ ^ (2 * n) * (x ⬝ᵥ P0 *ᵥ x - x ⬝ᵥ P *ᵥ x) := by
  have h := along_pow A hx n
  constructor
  · rw [idle_claim, dotProduct_add, dotProduct_mulVec, h, smul_dotProduct, dotProduct_sub, smul_eq_mul]; ring
  · have t : (A ^ n)ᵀ *ᵥ x = ρ ^ n • x := by rw [mulVec_transpose, h]
    rw [idle_doubt, sub_mulVec, dotProduct_sub, ← mulVec_mulVec, t, ← mulVec_mulVec, dotProduct_mulVec x (A ^ n), h, mulVec_smul, dotProduct_smul, smul_dotProduct, sub_mulVec, dotProduct_sub]
    simp only [smul_eq_mul]; ring

/-- **A direction that is kept** stays as it is. -/
theorem lasting {x : k → ℝ} (hx : x ᵥ* A = x) (w : k → ℝ) (P : Matrix k k ℝ) (n : ℕ) :
    x ⬝ᵥ (drift A w0)^[n] w = x ⬝ᵥ w ∧ x ⬝ᵥ (widen A P0)^[n] P *ᵥ x = x ⬝ᵥ P *ᵥ x := by
  have h := fading A P0 w0 (ρ := 1) (by rwa [one_smul]) w P n
  simp only [one_pow, one_mul, sub_sub_cancel] at h; exact h

/-- **When a way that was left is claimed above `g` again.** -/
theorem tried_again {x : k → ℝ} {ρ : ℝ} (hx : x ᵥ* A = ρ • x) (w : k → ℝ) (g : ℝ) (n : ℕ) :
    g < x ⬝ᵥ (drift A w0)^[n] w ↔ ρ ^ n * (x ⬝ᵥ w0 - x ⬝ᵥ w) < x ⬝ᵥ w0 - g := by
  rw [(fading A 0 w0 hx w 0 n).1]; constructor <;> intro h <;> linarith

/-- **Hope comes back**, to all that was hoped for at birth. -/
theorem hope_back {x : k → ℝ} {ρ : ℝ} (hx : x ᵥ* A = ρ • x) (h0 : 0 ≤ ρ) (h1 : ρ < 1) (w : k → ℝ) {g : ℝ} (hg : g < x ⬝ᵥ w0) :
    ∃ N, ∀ n ≥ N, g < x ⬝ᵥ (drift A w0)^[n] w := by
  have l : Tendsto (fun n => x ⬝ᵥ w0 - ρ ^ n * (x ⬝ᵥ w0 - x ⬝ᵥ w)) atTop (𝓝 (x ⬝ᵥ w0 - 0 * (x ⬝ᵥ w0 - x ⬝ᵥ w))) :=
    tendsto_const_nhds.sub ((tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const _)
  rw [zero_mul, sub_zero] at l
  obtain ⟨N, hN⟩ := eventually_atTop.1 (l.eventually (lt_mem_nhds hg))
  exact ⟨N, fun n hn => by rw [(fading A 0 w0 hx w 0 n).1]; exact hN n hn⟩

/-- **Without fading a way that was left stays left.** -/
theorem gone {x : k → ℝ} (hx : x ᵥ* A = x) {w : k → ℝ} {g : ℝ} (hg : x ⬝ᵥ w ≤ g) (n : ℕ) : x ⬝ᵥ (drift A w0)^[n] w ≤ g := by
  rw [(lasting A 0 w0 hx w 0 n).1]; exact hg

end Return
end Bamdp

#print axioms Bamdp.Return.still_right
#print axioms Bamdp.Return.idle_claim
#print axioms Bamdp.Return.idle_doubt
#print axioms Bamdp.Return.never_more
#print axioms Bamdp.Return.fading
#print axioms Bamdp.Return.lasting
#print axioms Bamdp.Return.tried_again
#print axioms Bamdp.Return.hope_back
#print axioms Bamdp.Return.gone
