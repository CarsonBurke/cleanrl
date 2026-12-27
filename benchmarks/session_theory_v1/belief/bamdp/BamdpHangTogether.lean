import BamdpSpreadIsDoubt

/-!
# When departures hang together over a life, by the return alone

Acts change later states, so a body adds up what is done over many turns. Should an agent's departures be fresh at each turn, or one way tried throughout? And for how long? No rule for that is put in here, only what a life's departures `w` bring: `b |G w|² - a |w|²`, `a` their price, `G` what the body makes of them in the states, `b` what the news in those is worth, use already reading it.

* `fresh`: if no single turn's departure pays for itself, departures that don't go with one another bring nothing in the mean, at ANY size.
* `gap`: and yet for a body that keeps what it is given, over `n` turns, with `a / b` between `n` and `(n + 1)(2 n + 1) / 6`, one departure held throughout brings something. So there the return's own best fresh size is nought, and only hanging together looks at all.
* `one_way`: where the body only ever adds up (`G ≥ 0`), no departure does better than the same without its turns back. How long one holds is a RESULT of the body: where it shows only changes in the act the best one flips each turn (the reader's case), and holding would be wrong.
* `kept_off`, `takes_hold`: let the size, in its log, and how each act leans on the agent's OWN earlier draw both follow the slope of the return. Then `log u - (r / 4) |w|²` never changes, so `u` is never lost; and any way that pays grows exponentially from any trace of it in the start. Mind that `u` is a free size and NOT what is shown, which is `u |w|²`: where no way pays that vanishes, as it should, with `u` above its floor. `BamdpFromFresh` has a floor on what is shown.

**Reading.** An agent needs no rule for holding a course, and none for how long. It needs to be able to lean on what it did before, by memory or by a state that carries it, and a worth in which acts of different turns come TOGETHER. One that adds up a part for each turn sees `fresh` only, and looking dies in the gap.

In numbers, 20 turns, starting from wholly FRESH draws, each act free to lean on all earlier draws, by the slope of the return: in 6 cases across the gap (a body that keeps all, one that forgets at .9) it came to hang together and grew, never turning back, after its size had first fallen to between .67 and .02. Kept to fresh draws it died in all 6. (That run moves the leans and the draw's own part by plain slopes, with no size apart, so it isn't the flow of the theorems.)

## Limits

* Small departures: `b` stands still and what is learned doesn't run out. As the agent grows sure and life runs out `b` falls, and looking stops when `b |G v|² < a |v|²` for all `v` (by hand); that isn't here.
* Use already reads the news. Where it is learned too, this freedom can kill looking: in the reader's runs each draw's own part shrank before use had caught up. One kind of act and of news a turn, a body that is linear, exact slopes.
* `takes_hold` has one draw at the start which all acts may lean on, its own part learned too. Many draws, each leant on only later, are in the numbers and not proved.
* `v` is a way with `pull v = μ v`. That any gap has one with `μ > 0` is well known and not shown.
-/

namespace Bamdp
namespace HangTogether

open Finset Matrix

variable {S T Ω : Type*} [Fintype S] [Fintype T] [Fintype Ω]

/-- What a life's departures `w` bring: `b` times the square of what the body makes of them, `G w`, less their price. -/
def worth (a b : ℝ) (G : Matrix S T ℝ) (w : T → ℝ) : ℝ := b * ((G *ᵥ w) ⬝ᵥ (G *ᵥ w)) - a * (w ⬝ᵥ w)

/-- The mean of it, when no turn's departure goes with another's. -/
theorem fresh_eq {p : Ω → ℝ} {w : Ω → T → ℝ} (apart : ∀ i j, i ≠ j → ∑ o, p o * (w o i * w o j) = 0) (a b : ℝ) (G : Matrix S T ℝ) :
    ∑ o, p o * worth a b G (w o) = ∑ i, (∑ o, p o * w o i ^ 2) * (b * ∑ s, G s i ^ 2 - a) := by
  classical
  have h1 : ∀ s, ∑ o, p o * (G *ᵥ w o) s ^ 2 = ∑ i, G s i ^ 2 * ∑ o, p o * w o i ^ 2 := fun s => by
    have e : ∀ o, p o * (G *ᵥ w o) s ^ 2 = ∑ i, ∑ j, G s i * G s j * (p o * (w o i * w o j)) := fun o => by
      simp only [mulVec, dotProduct]
      rw [sq, sum_mul_sum, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring
    rw [sum_congr rfl fun o _ => e o, sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm, sum_eq_single i]
    · rw [← mul_sum]; congr 1
      · ring
      · exact sum_congr rfl fun o _ => by ring
    · intro j _ ne; rw [← mul_sum, apart i j ne.symm, mul_zero]
    · intro h; exact absurd (mem_univ i) h
  have h2 : ∑ o, p o * worth a b G (w o) = b * ∑ s, ∑ o, p o * (G *ᵥ w o) s ^ 2 - a * ∑ i, ∑ o, p o * w o i ^ 2 := by
    rw [sum_comm, sum_comm (s := (univ : Finset T)), mul_sum, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun o _ => ?_
    simp only [worth, dotProduct, ← mul_sum, sq]; ring
  rw [h2, sum_congr rfl fun s _ => h1 s, sum_comm, mul_sum, mul_sum, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_mul]; ring

/-- **Fresh departures bring nothing, at any size**, where no single turn's pays for itself. -/
theorem fresh {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) {w : Ω → T → ℝ} (apart : ∀ i j, i ≠ j → ∑ o, p o * (w o i * w o j) = 0) {a b : ℝ} {G : Matrix S T ℝ} (each : ∀ i, b * ∑ s, G s i ^ 2 ≤ a) :
    ∑ o, p o * worth a b G (w o) ≤ 0 := by
  rw [fresh_eq apart]
  exact sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (sum_nonneg fun o _ => mul_nonneg (p0 o) (sq_nonneg _)) (by linarith [each i])

/-- **The body says how they hang together**: where it only ever adds up, no best departure turns back. -/
theorem one_way {a b : ℝ} (b0 : 0 ≤ b) {G : Matrix S T ℝ} (G0 : ∀ s t, 0 ≤ G s t) (w : T → ℝ) : worth a b G w ≤ worth a b G fun t => |w t| := by
  unfold worth
  have h : (fun t => |w t|) ⬝ᵥ (fun t => |w t|) = w ⬝ᵥ w := sum_congr rfl fun t _ => abs_mul_abs_self _
  rw [h]
  refine sub_le_sub_right (mul_le_mul_of_nonneg_left (sum_le_sum fun s _ => ?_) b0) _
  have k : |(G *ᵥ w) s| ≤ (G *ᵥ fun t => |w t|) s := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun t _ => by rw [abs_mul, abs_of_nonneg (G0 s t)])
  rw [← abs_mul_abs_self]
  exact mul_self_le_mul_self (abs_nonneg _) k

/-- A body that keeps all it is given. -/
def keeps (n : ℕ) : Matrix (Fin n) (Fin n) ℝ := fun s t => if t ≤ s then 1 else 0

/-- **The gap between**: fresh departures bring nothing at any size, one held throughout brings something. -/
theorem gap {n : ℕ} {a b : ℝ} (b0 : 0 ≤ b) (n0 : 0 < n) (lo : b * n ≤ a) (hi : 6 * a < b * ((n + 1) * (2 * n + 1))) :
    (∀ i, b * ∑ s, keeps n s i ^ 2 ≤ a) ∧ 0 < worth a b (keeps n) fun _ => 1 := by
  constructor
  · intro i
    refine le_trans (mul_le_mul_of_nonneg_left ?_ b0) lo
    calc ∑ s, keeps n s i ^ 2 ≤ ∑ _s : Fin n, (1 : ℝ) := sum_le_sum fun s _ => by unfold keeps; split_ifs <;> norm_num
      _ = n := by simp
  · have e : ∀ s : Fin n, (keeps n *ᵥ fun _ => 1) s = (s : ℝ) + 1 := fun s => by
      simp only [mulVec, dotProduct, keeps, mul_one, sum_boole]
      have : (univ.filter fun t : Fin n => t ≤ s) = Iic s := by ext; simp
      rw [this, Fin.card_Iic]; push_cast; ring
    have sq : ∀ m : ℕ, ∑ s : Fin m, ((s : ℝ) + 1) * ((s : ℝ) + 1) = m * (m + 1) * (2 * m + 1) / 6 := fun m => by
      induction m with
      | zero => simp
      | succ m ih => rw [Fin.sum_univ_castSucc]; simp only [Fin.val_castSucc, Fin.val_last]; rw [ih]; push_cast; ring
    have n1 : (0 : ℝ) < n := by exact_mod_cast n0
    unfold worth
    simp only [dotProduct, e, sq, mul_one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    nlinarith [mul_lt_mul_of_pos_left hi n1]

/-! ### Learning it -/

/-- The slope of `worth`, halved. -/
def pull (a b : ℝ) (G : Matrix S T ℝ) (w : T → ℝ) : T → ℝ := b • (Gᵀ *ᵥ (G *ᵥ w)) - a • w

theorem pull_dot (a b : ℝ) (G : Matrix S T ℝ) (v w : T → ℝ) : v ⬝ᵥ pull a b G w = b * ((G *ᵥ v) ⬝ᵥ (G *ᵥ w)) - a * (v ⬝ᵥ w) := by
  unfold pull
  rw [dotProduct_sub, dotProduct_smul, dotProduct_smul, dotProduct_mulVec, vecMul_transpose, smul_eq_mul, smul_eq_mul]

variable {a b r : ℝ} {G : Matrix S T ℝ} {l : ℝ → ℝ} {w : ℝ → T → ℝ}

theorem dot_deriv {f : T → ℝ} (v : T → ℝ) {t : ℝ} (d : ∀ i, HasDerivAt (fun s => w s i) (f i) t) : HasDerivAt (fun s => v ⬝ᵥ w s) (v ⬝ᵥ f) t :=
  HasDerivAt.fun_sum fun i _ => (d i).const_mul (v i)

theorem square_deriv {f : T → ℝ} {t : ℝ} (d : ∀ i, HasDerivAt (fun s => w s i) (f i) t) : HasDerivAt (fun s => w s ⬝ᵥ w s) (2 * (w t ⬝ᵥ f)) t := by
  have h := HasDerivAt.fun_sum fun i (_ : i ∈ univ) => (d i).mul (d i)
  convert h using 1
  · rfl
  · simp only [dotProduct]
    rw [mul_sum]; exact sum_congr rfl fun i _ => by ring

/-- **What doesn't change**: `l` the log of the size, `w` how each act leans on the agent's own draw. -/
theorem same (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * (Real.exp (l t) * worth a b G (w t))) t) (dw : ∀ t, 0 ≤ t → ∀ i, HasDerivAt (fun s => w s i) (2 * Real.exp (l t) * pull a b G (w t) i) t) {t : ℝ} (t0 : 0 ≤ t) :
    l t - r / 4 * (w t ⬝ᵥ w t) = l 0 - r / 4 * (w 0 ⬝ᵥ w 0) := by
  have d : ∀ x, 0 ≤ x → HasDerivAt (fun s => l s - r / 4 * (w s ⬝ᵥ w s)) 0 x := fun x hx => by
    convert (dl x hx).sub ((square_deriv (dw x hx)).const_mul (r / 4)) using 1
    have : w x ⬝ᵥ (fun i => 2 * Real.exp (l x) * pull a b G (w x) i) = 2 * Real.exp (l x) * worth a b G (w x) := by
      change w x ⬝ᵥ ((2 * Real.exp (l x)) • pull a b G (w x)) = _
      rw [dotProduct_smul, pull_dot, smul_eq_mul]; rfl
    rw [this]; ring
  have h1 := OffTheEdge.stays d le_rfl (fun _ _ _ => le_rfl) t0
  have h2 := OffTheEdge.stays (fun x hx => (d x hx).neg) le_rfl (fun _ _ _ => by simp) t0
  simp only [Pi.neg_apply] at h2
  linarith

/-- So the free size `e^l` is never lost. What is shown is `e^l |w|²`, and can be. -/
theorem kept_off (r0 : 0 ≤ r) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * (Real.exp (l t) * worth a b G (w t))) t) (dw : ∀ t, 0 ≤ t → ∀ i, HasDerivAt (fun s => w s i) (2 * Real.exp (l t) * pull a b G (w t) i) t) {t : ℝ} (t0 : 0 ≤ t) :
    Real.exp (l 0 - r / 4 * (w 0 ⬝ᵥ w 0)) ≤ Real.exp (l t) := by
  refine Real.exp_le_exp.2 ?_
  rw [← same dl dw t0]
  have : 0 ≤ w t ⬝ᵥ w t := sum_nonneg fun i _ => mul_self_nonneg _
  have := mul_nonneg (show 0 ≤ r / 4 by positivity) this
  linarith

/-- **And a way that pays takes hold**, from any trace of it in the start. -/
theorem takes_hold (r0 : 0 ≤ r) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * (Real.exp (l t) * worth a b G (w t))) t) (dw : ∀ t, 0 ≤ t → ∀ i, HasDerivAt (fun s => w s i) (2 * Real.exp (l t) * pull a b G (w t) i) t)
    {v : T → ℝ} {μ : ℝ} (μ0 : 0 ≤ μ) (way : pull a b G v = μ • v) {t : ℝ} (t0 : 0 ≤ t) :
    (v ⬝ᵥ w 0) ^ 2 * Real.exp (4 * μ * Real.exp (l 0 - r / 4 * (w 0 ⬝ᵥ w 0)) * t) ≤ (v ⬝ᵥ w t) ^ 2 := by
  set m := Real.exp (l 0 - r / 4 * (w 0 ⬝ᵥ w 0)) with hm
  have flip : ∀ x, v ⬝ᵥ pull a b G (w x) = μ * (v ⬝ᵥ w x) := fun x => by
    have h : w x ⬝ᵥ pull a b G v = μ * (w x ⬝ᵥ v) := by rw [way, dotProduct_smul, smul_eq_mul]
    rw [pull_dot, dotProduct_comm (G *ᵥ w x), dotProduct_comm (w x)] at h
    rw [pull_dot, h]
  have d : ∀ x, 0 ≤ x → HasDerivAt (fun s => (v ⬝ᵥ w s) ^ 2 * Real.exp (-(4 * μ * m * s))) (4 * μ * (Real.exp (l x) - m) * (v ⬝ᵥ w x) ^ 2 * Real.exp (-(4 * μ * m * x))) x := fun x hx => by
    have e : v ⬝ᵥ (fun i => 2 * Real.exp (l x) * pull a b G (w x) i) = 2 * Real.exp (l x) * (μ * (v ⬝ᵥ w x)) := by
      change v ⬝ᵥ ((2 * Real.exp (l x)) • pull a b G (w x)) = _
      rw [dotProduct_smul, flip, smul_eq_mul]
    have h := dot_deriv v (dw x hx)
    rw [e] at h
    convert (h.pow 2).mul (((hasDerivAt_id x).const_mul (4 * μ * m)).neg.exp) using 1
    · funext s; simp
    · simp only [Pi.neg_apply, Pi.pow_apply, id_eq]; norm_num; ring
  have h := OffTheEdge.stays d (m := (v ⬝ᵥ w 0) ^ 2) (by simp) (fun x hx _ => by
    have := kept_off r0 dl dw hx
    have : 0 ≤ Real.exp (l x) - m := by linarith
    positivity) t0
  have := mul_le_mul_of_nonneg_right h (Real.exp_pos (4 * μ * m * t)).le
  rwa [mul_assoc ((v ⬝ᵥ w t) ^ 2), ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one] at this

end HangTogether
end Bamdp
#print axioms Bamdp.HangTogether.fresh
#print axioms Bamdp.HangTogether.one_way
#print axioms Bamdp.HangTogether.gap
#print axioms Bamdp.HangTogether.same
#print axioms Bamdp.HangTogether.kept_off
#print axioms Bamdp.HangTogether.takes_hold
