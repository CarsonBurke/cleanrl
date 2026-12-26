import BamdpDelayed

/-!
# A reading of `BamdpDelayed`

* `runs_away`: `Settled`, and all that `steadies` and `dead_root` ask, don't make the settled rule the right measure. In `x' = 2 x + a`, paid `x' v - a² / 2`, an agent that is told `v` earns about `2^N` where that rule earns a fixed pay an act.
* `told_most`, `told_least`: where each place is charged at once or later (`Charged`), it is. No agent on any record beats the settled rule told `v` by more than a sum free of `N`, and `lacks` over a life is the real loss up to a factor and such a sum. `charged_all`: `Q > 0` is enough. `cart_charged`: place and speed is one.
* `slow_two`: the weights of `fades` in one slow number: `Σ c² = (1 + l²) / (1 - l)²`, and there are no others for that stretch.

The agent here sees what it is told by finitely many signs (`Sight`), as in the floors; a normal pay goes the same way (by hand).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Delayed
namespace Checks
open OnePrice LinearBody

/-! ### Any agent, told `w` or not, and its real pay -/

section Pay
variable {s u k O R T : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype T]

/-- **What an agent is told beside the place**: after an act it sees `c`, with chance `p`, that may hang on all before and on where it came to; and it keeps any record. -/
structure Sight (s u O R T : Type*) [Fintype T] where
  p : R → (s → ℝ) → T → ℝ
  nn : ∀ h x c, 0 ≤ p h x c
  one : ∀ h x, ∑ c, p h x c = 1
  nx : R → (u → ℝ) → O → T → R

variable (S : Slow s u k O) (P : Moves s u) (Z : Matrix s s ℝ) (V : Sight s u O R T) (σ : ℕ → R → (s → ℝ) → u → ℝ)

/-- Where an act leads. -/
def lands (x : s → ℝ) (a : u → ℝ) (o : O) : s → ℝ := S.A *ᵥ x + S.B *ᵥ a + S.κ o

/-- The mean over one act. -/
noncomputable def on (h : R) (x : s → ℝ) (a : u → ℝ) (F : R → (s → ℝ) → ℝ) : ℝ := lot fun o => ∑ c, V.p h (lands S x a o) c * F (V.nx h a o c) (lands S x a o)

variable {S V} in
lemma on_le {h x a} {F F' : R → (s → ℝ) → ℝ} (H : ∀ h x, F h x ≤ F' h x) : on S V h x a F ≤ on S V h x a F' := lot_le fun _ => sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (H _ _) (V.nn _ _ _)
lemma on_add (h x a) (F F' : R → (s → ℝ) → ℝ) : on S V h x a (fun h x => F h x + F' h x) = on S V h x a F + on S V h x a F' := by
  simp only [on, mul_add, sum_add_distrib, lot_add]
lemma on_place (h x a) (F : (s → ℝ) → ℝ) : on S V h x a (fun _ x => F x) = lot fun o => F (lands S x a o) := by simp only [on, ← sum_mul, V.one, one_mul]
lemma on_const (h x a) (t : ℝ) : on S V h x a (fun _ _ => t) = t := by rw [on_place, lot_const]

/-- What `f` sums to over `n` acts, in the mean. The agent may know the acts to go. -/
noncomputable def summed (f : (s → ℝ) → (u → ℝ) → ℝ) : ℕ → R → (s → ℝ) → ℝ
  | 0, _, _ => 0
  | n + 1, h, x => f x (σ (n + 1) h x) + on S V h x (σ (n + 1) h x) (summed f n)
/-- What `φ` is at the end, in the mean. -/
noncomputable def ended (φ : (s → ℝ) → ℝ) : ℕ → R → (s → ℝ) → ℝ
  | 0, _, x => φ x
  | n + 1, h, x => on S V h x (σ (n + 1) h x) (ended φ n)

/-- The mean pay of an act. -/
noncomputable def paid (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) : ℝ := lot fun o => P.pays (S.Hᵀ *ᵥ w) a (lands S x a o)
/-- What the settled rule told `w` earns an act, in the long run. -/
noncomputable def gains (w : k → ℝ) : ℝ := (w ⬝ᵥ S.E *ᵥ w - lot fun o => S.κ o ⬝ᵥ (P.Q + Z) *ᵥ S.κ o) / 2

variable {S P Z V σ}

/-- `one_act` over a life. -/
theorem whole_life (h : Settled P Z S) (w : k → ℝ) (n) : ∀ r x, summed S V σ (paid S P w) n r x = n * gains S P Z w + S.worth Z w x - ended S V σ (S.worth Z w) n r x - summed S V σ (S.lacks w) n r x := by
  induction n with
  | zero => intro r x; simp [summed, ended]
  | succ n ih =>
    intro r x
    set a := σ (n + 1) r x with ha
    have e : on S V r x a (summed S V σ (paid S P w) n) + on S V r x a (ended S V σ (S.worth Z w) n) + on S V r x a (summed S V σ (S.lacks w) n) = n * gains S P Z w + lot fun o => S.worth Z w (lands S x a o) := by
      rw [← on_add, ← on_add, ← on_place S V r x a, ← on_const S V r x a (n * gains S P Z w), ← on_add]
      congr 1; funext r x; rw [ih]; ring
    have o := one_act h w x a
    rw [lot_add] at o
    change paid S P w x a + _ = _ + gains S P Z w - _ at o
    change paid S P w x a + _ = _ - on S V r x a _ - (S.lacks w x a + _)
    change _ + lot (fun o => S.worth Z w (lands S x a o)) = _ at o
    push_cast; linarith

/-- **What is asked of the body so that running off never pays**: each place, or how it got there, costs something. `W` weighs places; it falls by `η` an act but for what the act and the place are charged. For `Q > 0`, `R ≥ 0` take `W = Q`, `η = 1` (`charged_all`). -/
structure Charged (P : Moves s u) (Z W : Matrix s s ℝ) (η b : ℝ) : Prop where
  hW : W.PosDef
  η0 : 0 < η
  η1 : η ≤ 1
  b1 : 1 ≤ b
  hZ : ∀ y, 0 ≤ y ⬝ᵥ Z *ᵥ y
  wide : ∀ y, y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y ≤ b * (y ⬝ᵥ W *ᵥ y)
  seen : ∀ y e, (P.A *ᵥ y + P.B *ᵥ e) ⬝ᵥ W *ᵥ (P.A *ᵥ y + P.B *ᵥ e) ≤ (1 - η) * (y ⬝ᵥ W *ᵥ y) + (P.A *ᵥ y + P.B *ᵥ e) ⬝ᵥ P.Q *ᵥ (P.A *ᵥ y + P.B *ᵥ e) + e ⬝ᵥ P.R *ᵥ e

variable {W : Matrix s s ℝ} {η b : ℝ}

lemma lot_form {N : Matrix s s ℝ} (hN : Nᵀ = N) (y : s → ℝ) : (lot fun o => (y + S.κ o) ⬝ᵥ N *ᵥ (y + S.κ o)) = y ⬝ᵥ N *ᵥ y + lot fun o => S.κ o ⬝ᵥ N *ᵥ S.κ o := by
  have e : ∀ o, (y + S.κ o) ⬝ᵥ N *ᵥ (y + S.κ o) = y ⬝ᵥ N *ᵥ y + 2 * (S.κ o ⬝ᵥ N *ᵥ y) + S.κ o ⬝ᵥ N *ᵥ S.κ o := fun o => by
    rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, Moves.swap hN y (S.κ o)]; ring
  have z : (lot fun o => S.κ o ⬝ᵥ N *ᵥ y) = 0 := by rw [lot, ← mul_sum, ← sum_dotProduct, S.even]; simp
  simp only [e]; rw [lot_add, lot_add, lot_const, lot_mul, z]; ring

lemma off_act (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) (o : O) : lands S x a o - S.rest w = lands S (x - S.rest w) (a - S.act w (S.rest w)) o := by
  have h := S.rest_stays w
  have h2 : S.rest w = S.A *ᵥ S.rest w + S.B *ᵥ S.act w (S.rest w) := by
    nth_rw 1 [← h]; rw [Slow.act, Slow.L, mulVec_sub, sub_mulVec, mulVec_mulVec (S.rest w)]; abel
  nth_rw 1 [h2]; simp only [lands, mulVec_sub]; abel

lemma off_lacks (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) : S.lacks w x a = S.lacks 0 (x - S.rest w) (a - S.act w (S.rest w)) := by
  have : a - S.act w x = a - S.act w (S.rest w) - S.act 0 (x - S.rest w) := by simp only [Slow.act, mulVec_sub, mulVec_zero]; abel
  rw [Slow.lacks, Slow.lacks, this]

/-- How far a place is from where it rests. -/
noncomputable def far (S : Slow s u k O) (Z W : Matrix s s ℝ) (w : k → ℝ) (x : s → ℝ) : ℝ := ((x - S.rest w) ⬝ᵥ Z *ᵥ (x - S.rest w) + (x - S.rest w) ⬝ᵥ W *ᵥ (x - S.rest w)) / 2
/-- What the kicks of an act bring to it. -/
noncomputable def brings (S : Slow s u k O) (Z W : Matrix s s ℝ) : ℝ := ((lot fun o => S.κ o ⬝ᵥ Z *ᵥ S.κ o) + lot fun o => S.κ o ⬝ᵥ W *ᵥ S.κ o) / 2

lemma far_nn (H : Charged P Z W η b) (w x) : 0 ≤ far S Z W w x := div_nonneg (add_nonneg (H.hZ _) (Gaussian.form_nonneg H.hW _)) zero_le_two
lemma brings_nn (H : Charged P Z W η b) : 0 ≤ brings S Z W := div_nonneg (add_nonneg (lot_nonneg fun _ => H.hZ _) (lot_nonneg fun _ => Gaussian.form_nonneg H.hW _)) zero_le_two

/-- One act: to be far off at the end has been paid for, and what one is off now counts for less. -/
lemma far_act (h : Settled P Z S) (H : Charged P Z W η b) {τ : ℝ} (t0 : 0 ≤ τ) (t1 : τ ≤ 1) (w x a) :
    τ * (lot fun o => far S Z W w (lands S x a o)) ≤ S.lacks w x a + τ * (1 - η / b) * far S Z W w x + τ * brings S Z W := by
  have sW : Wᵀ = W := by simpa [conjTranspose_eq_transpose_of_trivial] using H.hW.isHermitian.eq
  have b0 : 0 < b := by linarith [H.b1]
  set y := x - S.rest w with hy
  set e := a - S.act w (S.rest w) with he
  set z := S.A *ᵥ y + S.B *ᵥ e with hz
  have ly : ∀ o, lands S x a o - S.rest w = z + S.κ o := fun o => off_act w x a o
  have l0 : 0 ≤ S.lacks w x a := div_nonneg (by simpa using S.hM.posSemidef.dotProduct_mulVec_nonneg (a - S.act w x)) zero_le_two
  have o1 := one_act h 0 y e
  have o2 : S.lacks w x a = (z ⬝ᵥ P.Q *ᵥ z + z ⬝ᵥ Z *ᵥ z + e ⬝ᵥ P.R *ᵥ e - y ⬝ᵥ Z *ᵥ y) / 2 := by
    rw [off_lacks, ← hy, ← he]
    have e1 : ∀ o, P.pays (S.Hᵀ *ᵥ 0) e (z + S.κ o) + S.worth Z 0 (z + S.κ o) = (-1 / 2) * ((z + S.κ o) ⬝ᵥ P.Q *ᵥ (z + S.κ o)) + (-1 / 2) * ((z + S.κ o) ⬝ᵥ Z *ᵥ (z + S.κ o)) + (-1 / 2) * (e ⬝ᵥ P.R *ᵥ e) := fun o => by
      simp only [Moves.pays, Slow.worth, mulVec_zero, dotProduct_zero]; ring
    rw [← hz] at o1
    simp only [e1] at o1
    rw [lot_add, lot_add, lot_const, lot_mul, lot_mul, lot_form P.hQ, lot_form h.symm] at o1
    simp only [Slow.worth, mulVec_zero, dotProduct_zero, add_mulVec, dotProduct_add] at o1
    rw [lot_add] at o1; linarith
  have f1 : (lot fun o => far S Z W w (lands S x a o)) = (z ⬝ᵥ Z *ᵥ z + z ⬝ᵥ W *ᵥ z) / 2 + brings S Z W := by
    have : ∀ o, far S Z W w (lands S x a o) = 1 / 2 * ((z + S.κ o) ⬝ᵥ Z *ᵥ (z + S.κ o)) + 1 / 2 * ((z + S.κ o) ⬝ᵥ W *ᵥ (z + S.κ o)) := fun o => by rw [far, ly]; ring
    simp only [this]; rw [lot_add, lot_mul, lot_mul, lot_form h.symm, lot_form sW, brings]; ring
  have sn := H.seen y e
  rw [← h.A, ← h.B, ← hz] at sn
  have wd : η / b * (y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y) ≤ η * (y ⬝ᵥ W *ᵥ y) := by
    refine (mul_le_mul_of_nonneg_left (H.wide y) (div_nonneg H.η0.le b0.le)).trans (le_of_eq ?_); field_simp
  have key : (z ⬝ᵥ Z *ᵥ z + z ⬝ᵥ W *ᵥ z) / 2 ≤ S.lacks w x a + (1 - η / b) * far S Z W w x := by
    rw [o2, far, ← hy]; linarith
  rw [f1]
  have k2 := mul_le_mul_of_nonneg_left key t0
  have k3 : τ * S.lacks w x a ≤ S.lacks w x a := mul_le_of_le_one_left l0 t1
  linarith

/-- Over a life: how far off it ends is no more than what it lacked, and a sum that stays. -/
theorem far_end (h : Settled P Z S) (H : Charged P Z W η b) (w : k → ℝ) (n) : ∀ r x, ended S V σ (far S Z W w) n r x ≤ summed S V σ (S.lacks w) n r x + (1 - η / b) ^ n * far S Z W w x + brings S Z W * ∑ i ∈ range n, (1 - η / b) ^ i := by
  have b0 : 0 < b := by linarith [H.b1]
  have q0 : 0 ≤ 1 - η / b := by rw [sub_nonneg, div_le_one b0]; linarith [H.η1, H.b1]
  have q1 : 1 - η / b ≤ 1 := by linarith [div_nonneg H.η0.le b0.le]
  induction n with
  | zero => intro r x; simp [summed, ended]
  | succ n ih =>
    intro r x
    set a := σ (n + 1) r x with ha
    have e1 := on_le (S := S) (V := V) (h := r) (x := x) (a := a) ih
    rw [on_add, on_add, on_const, on_place S V r x a (fun x => (1 - η / b) ^ n * far S Z W w x), lot_mul] at e1
    have e2 := far_act h H (pow_nonneg q0 n) (pow_le_one₀ q0 q1) w x a
    rw [sum_range_succ, mul_add, pow_succ]
    change on S V r x a _ ≤ S.lacks w x a + on S V r x a _ + _ + _
    linarith

lemma between {W : Matrix s s ℝ} (hW : W.PosDef) (y c : s → ℝ) : y ⬝ᵥ c ≤ y ⬝ᵥ W *ᵥ y / 4 + c ⬝ᵥ W⁻¹ *ᵥ c := by
  have sW : Wᵀ = W := by simpa [conjTranspose_eq_transpose_of_trivial] using hW.isHermitian.eq
  have uW : IsUnit W.det := (isUnit_iff_isUnit_det _).1 hW.isUnit
  have g := Gaussian.form_nonneg hW (y - (2 : ℝ) • W⁻¹ *ᵥ c)
  have e : W *ᵥ (W⁻¹ *ᵥ c) = c := by rw [mulVec_mulVec, mul_nonsing_inv _ uW, one_mulVec]
  rw [mulVec_sub, mulVec_smul, e, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct, dotProduct_smul, dotProduct_smul, Moves.swap sW (W⁻¹ *ᵥ c) y, e, dotProduct_comm (W⁻¹ *ᵥ c) c] at g
  simp only [smul_eq_mul] at g; linarith

/-- **In such a body `lacks` is the real loss, in order, for every agent.** Let `g = gains` be what the settled rule told `w` earns an act. No agent, were it told `w`, the kicks as they fall and `N`, earns more than `N g`, a sum that doesn't grow with `N`, less a share of its own `lacks`. -/
theorem told_most (h : Settled P Z S) (H : Charged P Z W η b) (w : k → ℝ) : ∃ C : (s → ℝ) → ℝ, ∀ {R T : Type*} [Fintype T] (V : Sight s u O R T) (σ : ℕ → R → (s → ℝ) → u → ℝ) (n r x),
    summed S V σ (paid S P w) n r x ≤ n * gains S P Z w + C x - 1 / (2 * b) * summed S V σ (S.lacks w) n r x := by
  have b0 : 0 < b := by linarith [H.b1]
  have b2 : 0 < 1 / (2 * b) := by positivity
  have b3 : 1 / (2 * b) ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) (by linarith [H.b1])
  have q0 : 0 ≤ 1 - η / b := by rw [sub_nonneg, div_le_one b0]; linarith [H.η1, H.b1]
  have q2 : 0 < η / b := div_pos H.η0 b0
  set t := S.rest w with ht
  set p := S.Lᵀ *ᵥ ((1 - S.L)ᵀ⁻¹ *ᵥ (S.Hᵀ *ᵥ w)) with hp
  set c := Z *ᵥ t - p with hc
  set c0 := c ⬝ᵥ W⁻¹ *ᵥ c + t ⬝ᵥ Z *ᵥ t / 2 - t ⬝ᵥ p with hc0
  have B := brings_nn (S := S) H
  -- the worst the last place can be worth
  have e1 : ∀ x, -S.worth Z w x ≤ (1 - 1 / (2 * b)) * far S Z W w x + c0 := fun x => by
    set y := x - t with hy
    have hx : x = y + t := by rw [hy]; abel
    have w1 : -S.worth Z w x = y ⬝ᵥ Z *ᵥ y / 2 + y ⬝ᵥ c + t ⬝ᵥ Z *ᵥ t / 2 - t ⬝ᵥ p := by
      rw [Slow.worth, ← hp, hx, mulVec_add, dotProduct_add (y + t), add_dotProduct y t (Z *ᵥ y), add_dotProduct y t (Z *ᵥ t), add_dotProduct y t p, Moves.swap h.symm t y, hc, dotProduct_sub]; ring
    have w2 : y ⬝ᵥ c ≤ y ⬝ᵥ W *ᵥ y / 4 + c ⬝ᵥ W⁻¹ *ᵥ c := between H.hW y c
    have w3 : 1 / (2 * b) * (y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y) ≤ y ⬝ᵥ W *ᵥ y / 2 := by
      refine (mul_le_mul_of_nonneg_left (H.wide y) b2.le).trans (le_of_eq ?_); field_simp
    rw [w1, far, ← ht, ← hy, hc0]; linarith
  refine ⟨fun x => S.worth Z w x + (far S Z W w x + brings S Z W * (b / η)) + c0, fun V σ n r x => ?_⟩
  have e2 : ∀ n r x, -ended S V σ (S.worth Z w) n r x ≤ (1 - 1 / (2 * b)) * ended S V σ (far S Z W w) n r x + c0 := fun n => by
    induction n with
    | zero => intro r x; exact e1 x
    | succ n ih =>
      intro r x
      set a := σ (n + 1) r x with ha
      have m1 : 0 ≤ on S V r x a (fun h x => ended S V σ (S.worth Z w) n h x + ((1 - 1 / (2 * b)) * ended S V σ (far S Z W w) n h x + c0)) := by
        rw [← on_const S V r x a 0]; exact on_le fun h x => by linarith [ih h x]
      rw [on_add, on_add, on_const] at m1
      have m2 : on S V r x a (fun h x => (1 - 1 / (2 * b)) * ended S V σ (far S Z W w) n h x) = (1 - 1 / (2 * b)) * on S V r x a (ended S V σ (far S Z W w) n) := by
        simp only [on, ← lot_mul, mul_sum]; congr 1; funext o; exact sum_congr rfl fun c _ => by ring
      rw [m2] at m1
      change -on S V r x a _ ≤ _ * on S V r x a _ + _; linarith
  have e3 := far_end (V := V) (σ := σ) h H w n r x
  have f0 := far_nn (S := S) H w x
  have e4 : (1 - η / b) ^ n * far S Z W w x ≤ far S Z W w x := mul_le_of_le_one_left f0 (pow_le_one₀ q0 (by linarith))
  have e5 : ∑ i ∈ range n, (1 - η / b) ^ i ≤ b / η := by
    have g := mul_neg_geom_sum (1 - η / b) n
    have g2 := pow_nonneg q0 n
    rw [show b / η = 1 / (η / b) by rw [one_div_div], le_div_iff₀ q2]
    rw [sub_sub_cancel] at g; linarith
  have e6 := mul_le_mul_of_nonneg_left e5 B
  have e7 : ended S V σ (far S Z W w) n r x ≤ summed S V σ (S.lacks w) n r x + (far S Z W w x + brings S Z W * (b / η)) := by linarith
  have e8 := mul_le_mul_of_nonneg_left e7 (by linarith : 0 ≤ 1 - 1 / (2 * b))
  have e9 : (1 - 1 / (2 * b)) * (far S Z W w x + brings S Z W * (b / η)) ≤ far S Z W w x + brings S Z W * (b / η) :=
    mul_le_of_le_one_left (add_nonneg f0 (mul_nonneg B (div_nonneg b0.le H.η0.le))) (by linarith)
  have e10 := e2 n r x
  rw [whole_life h w n r x]; linarith

/-- The other side: any agent earns `N g`, less its `lacks` and a sum that stays. So the settled rule told `w` is within that sum of the best. -/
theorem told_least (h : Settled P Z S) (hZ : Z.PosDef) (w : k → ℝ) : ∃ C : (s → ℝ) → ℝ, ∀ {R T : Type*} [Fintype T] (V : Sight s u O R T) (σ : ℕ → R → (s → ℝ) → u → ℝ) (n r x),
    n * gains S P Z w - C x - summed S V σ (S.lacks w) n r x ≤ summed S V σ (paid S P w) n r x := by
  set p := S.Lᵀ *ᵥ ((1 - S.L)ᵀ⁻¹ *ᵥ (S.Hᵀ *ᵥ w)) with hp
  have e1 : ∀ x, S.worth Z w x ≤ p ⬝ᵥ Z⁻¹ *ᵥ p / 2 := fun x => by
    have uZ : IsUnit Z.det := (isUnit_iff_isUnit_det _).1 hZ.isUnit
    have g := Gaussian.form_nonneg hZ (x - Z⁻¹ *ᵥ p)
    have e : Z *ᵥ (Z⁻¹ *ᵥ p) = p := by rw [mulVec_mulVec, mul_nonsing_inv _ uZ, one_mulVec]
    rw [mulVec_sub, e, sub_dotProduct, dotProduct_sub, dotProduct_sub, Moves.swap h.symm (Z⁻¹ *ᵥ p) x, e, dotProduct_comm (Z⁻¹ *ᵥ p) p] at g
    rw [Slow.worth, ← hp]; linarith
  refine ⟨fun x => p ⬝ᵥ Z⁻¹ *ᵥ p / 2 - S.worth Z w x, fun V σ n r x => ?_⟩
  have e2 : ∀ n r x, ended S V σ (S.worth Z w) n r x ≤ p ⬝ᵥ Z⁻¹ *ᵥ p / 2 := fun n => by
    induction n with
    | zero => exact fun _ => e1
    | succ n ih => intro r x; exact (on_le ih).trans (on_const S V _ _ _ _).le
  rw [whole_life h w n r x]; linarith [e2 n r x]
end Pay
/-- Where each place is charged, and no act pays by itself, `Charged` holds. -/
theorem charged_all {s u : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] {P : Moves s u} {Z : Matrix s s ℝ} (hQ : P.Q.PosDef) (hR : P.R.PosSemidef) (hZ : Z.PosSemidef) : ∃ b, Charged P Z P.Q 1 b := by
  have z0 : ∀ y, 0 ≤ y ⬝ᵥ Z *ᵥ y := fun y => by simpa using hZ.dotProduct_mulVec_nonneg y
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor (hQ.add_posSemidef hZ)
  obtain ⟨a, a0, ha⟩ := held_by hQ J
  refine ⟨a + 1, hQ, one_pos, le_rfl, by linarith, z0, fun y => ?_, fun y e => ?_⟩
  · have h1 : y ⬝ᵥ (P.Q + Z) *ᵥ y = ∑ i, (J i ⬝ᵥ y) ^ 2 := by
      rw [hJ, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, dotProduct]; exact sum_congr rfl fun i _ => (sq _).symm
    rw [add_mulVec, dotProduct_add] at h1
    have := Gaussian.form_nonneg hQ y
    linarith [ha y]
  · have := hR.dotProduct_mulVec_nonneg e
    simp only [star_trivial] at this; linarith

/-! ### Place and speed is such a body -/

section Cart
open scoped Kronecker
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

lemma lines_form (a b c : ℝ) (x : ι × Fin 2 → ℝ) : x ⬝ᵥ ((1 : Matrix ι ι ℝ) ⊗ₖ !![a, b; b, c]) *ᵥ x = ∑ i, (a * x (i, 0) ^ 2 + 2 * b * x (i, 0) * x (i, 1) + c * x (i, 1) ^ 2) := by
  simp only [mulVec, dotProduct, Fintype.sum_prod_type, Fin.sum_univ_two, kroneckerMap_apply, Matrix.one_apply, ite_mul, one_mul, zero_mul]
  refine sum_congr rfl fun i _ => ?_
  simp [Finset.sum_add_distrib]; ring

/-- So in place and speed, any number of lines, however kicked, the settled rule told `v` is within a sum of the best (`told_most`). -/
theorem cart_charged : Charged (cartP ι) (1 ⊗ₖ !![2, 3; 3, 6]) (1 ⊗ₖ !![1 / 4, 0; 0, 1 / 4]) (1 / 4) 32 := by
  have w : (1 : Matrix ι ι ℝ) ⊗ₖ !![(1 / 4 : ℝ), 0; 0, 1 / 4] = (1 / 4 : ℝ) • 1 := by
    rw [cart_one, ← kronecker_smul]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp
  refine ⟨by rw [w]; exact PosDef.one.smul (by norm_num), by norm_num, by norm_num, by norm_num, fun y => ?_, fun y => ?_, fun y e => ?_⟩
  · rw [lines_form]; exact sum_nonneg fun i _ => by nlinarith [sq_nonneg (2 * y (i, 0) + 3 * y (i, 1)), sq_nonneg (y (i, 1))]
  · rw [lines_form, lines_form, ← sum_add_distrib, mul_sum]
    exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (23 * y (i, 0) - 12 * y (i, 1)), sq_nonneg (y (i, 1))]
  · set z := (cartP ι).A *ᵥ y + (cartP ι).B *ᵥ e with hz
    have z0 : ∀ i, z (i, 0) = y (i, 0) + y (i, 1) := fun i => by
      simp [hz, cartP, cartA, cartB, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]
    have z1 : ∀ i, z (i, 1) = y (i, 1) + e (i, 0) := fun i => by
      simp [hz, cartP, cartA, cartB, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]
    have eR : e ⬝ᵥ (cartP ι).R *ᵥ e = ∑ i, 3 * e (i, 0) ^ 2 := by
      simp only [cartP, mulVec, dotProduct, Fintype.sum_prod_type, kroneckerMap_apply, Matrix.one_apply, ite_mul, one_mul, zero_mul]
      refine sum_congr rfl fun i _ => ?_
      simp; ring
    have eQ : z ⬝ᵥ (cartP ι).Q *ᵥ z = ∑ i, z (i, 0) ^ 2 := by
      change z ⬝ᵥ (1 ⊗ₖ !![1, 0; 0, 0]) *ᵥ z = _
      rw [lines_form]; exact sum_congr rfl fun i _ => by ring
    rw [lines_form, lines_form, eR, eQ, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [z0, z1]
    nlinarith [sq_nonneg (y (i, 1) - 3 * (y (i, 0) + y (i, 1))), sq_nonneg (y (i, 1) - 4 * e (i, 0)), sq_nonneg (y (i, 1)), sq_nonneg (y (i, 0) + y (i, 1)), sq_nonneg (e (i, 0))]
end Cart

/-! ### And without it: a body with all the file asks, where the settled rule is the wrong measure -/

section Away

/-- `x' = 2 x + a`, paid `x' v - a² / 2`. -/
def awayP : Moves Unit Unit := ⟨(2 : ℝ) • 1, 1, 0, 1, by simp, by simp⟩

lemma away_L : (1 : Matrix Unit Unit ℝ) - ((2 : ℝ) • 1 - 1 * (3 / 2 : ℝ) • 1) = (1 / 2 : ℝ) • 1 := by ext i j; simp; norm_num

lemma away_unit : IsUnit ((1 : Matrix Unit Unit ℝ) - ((2 : ℝ) • 1 - 1 * (3 / 2 : ℝ) • 1)).det := by rw [away_L]; simp

noncomputable def away : Slow Unit Unit Unit Unit where
  A := (2 : ℝ) • 1
  B := 1
  H := 1
  K := (3 / 2 : ℝ) • 1
  M := (4 : ℝ) • 1
  hM := PosDef.one.smul (by norm_num)
  κ _ := 0
  even := by simp
  Y := 1
  hY := one_pos
  hold := away_unit
  all := can_hold away_unit fun z => ⟨z, -z, by ext i; simp [smul_mulVec]; ring, by simp⟩

lemma away_settled : Settled awayP ((3 : ℝ) • 1) away := by
  have i4 : away.M⁻¹ = (1 / 4 : ℝ) • 1 := inv_eq_right_inv (by ext i j; simp [away])
  refine ⟨by simp, rfl, rfl, ?_, ?_, ?_⟩
  · ext i j; simp [away, awayP]; norm_num
  · rw [i4]; ext i j; simp [away, awayP]; norm_num
  · ext i j; simp [away, awayP]; norm_num

/-- **All `steadies` and `dead_root` ask holds here, and yet an agent told `v = 1` that pushes 1 at each act earns `2^(N+1) - 2 - 3N/2`**, where the settled rule earns a fixed pay an act. -/
theorem runs_away : Settled awayP ((3 : ℝ) • 1) away ∧ (awayP.Q + (3 : ℝ) • 1).PosDef ∧ (awayP.Q + away.Kᵀ * awayP.R * away.K).PosDef ∧
    ∀ (V : Sight Unit Unit Unit Unit Unit) (n : ℕ), summed away V (fun _ _ _ _ => 1) (paid away awayP 1) n () 0 = 2 ^ (n + 1) - 2 - 3 / 2 * n := by
  refine ⟨away_settled, ?_, ?_, fun V n => ?_⟩
  · have : awayP.Q + (3 : ℝ) • 1 = (3 : ℝ) • 1 := by simp [awayP]
    rw [this]; exact PosDef.one.smul (by norm_num)
  · have : awayP.Q + away.Kᵀ * awayP.R * away.K = (9 / 4 : ℝ) • 1 := by ext i j; simp [awayP, away]; norm_num
    rw [this]; exact PosDef.one.smul (by norm_num)
  · have l : ∀ x o, lands away x 1 o = fun _ => 2 * x () + 1 := fun x o => by funext i; simp [lands, away, smul_mulVec]
    have key : ∀ (n : ℕ) (r : Unit) (x : Unit → ℝ), summed away V (fun _ _ _ _ => 1) (paid away awayP 1) n r x = (2 ^ (n + 1) - 2) * (x () + 1) - 3 / 2 * n := fun n => by
      induction n with
      | zero => intro r x; simp [summed]
      | succ n ih =>
        intro r x
        have e1 : paid away awayP 1 x 1 = 2 * x () + 1 - 1 / 2 := by
          simp only [paid, l]; rw [lot_const]; simp [Moves.pays, away, awayP, dotProduct]
        have e2 : on away V r x 1 (summed away V (fun _ _ _ _ => 1) (paid away awayP 1) n) = (2 ^ (n + 1) - 2) * ((2 * x () + 1) + 1) - 3 / 2 * n := by
          rw [← on_const away V r x 1 ((2 ^ (n + 1) - 2) * ((2 * x () + 1) + 1) - 3 / 2 * n)]
          simp only [on, ih, l]
        change paid away awayP 1 x 1 + on away V r x 1 _ = _
        rw [e1, e2]; push_cast; ring
    rw [key]; simp
end Away

/-! ### How heavy the weights must be in a slow body -/

/-- One number that keeps `l` of itself an act, held for as many acts as it has numbers and one: any weights that forget the start have `Σ c² = (1 + l²) / (1 - l)²`, about `2 / (1 - l)²`. No choice of weights helps, only a longer stretch. -/
theorem slow_two {l : ℝ} (h0 : l ≠ 0) (h1 : l ≠ 1) {c : ℕ → ℝ} (h : Fades (1 : Matrix Unit Unit ℝ) (l • 1) 2 c) : ∑ j ∈ range 2, c j ^ 2 = (1 + l ^ 2) / (1 - l) ^ 2 := by
  have e1 := h.one
  have e2 := congrFun (congrFun h.gone ()) ()
  simp [sum_range_succ, smul_pow] at e1 e2
  have d : 1 - l ≠ 0 := sub_ne_zero.2 h1.symm
  have e3 : c 0 + c 1 * l = 0 := by
    have : l * (c 0 + c 1 * l) = 0 := by linarith
    exact (mul_eq_zero.1 this).resolve_left h0
  have c1 : c 1 = 1 / (1 - l) := by rw [eq_div_iff d]; linarith
  have c0 : c 0 = -l / (1 - l) := by rw [show c 0 = 1 - c 1 by linarith, c1]; field_simp; ring
  simp only [sum_range_succ, sum_range_zero, c0, c1]; field_simp; ring
end Checks
end Delayed
end Bamdp

#print axioms Bamdp.Delayed.Checks.whole_life
#print axioms Bamdp.Delayed.Checks.told_most
#print axioms Bamdp.Delayed.Checks.told_least
#print axioms Bamdp.Delayed.Checks.charged_all
#print axioms Bamdp.Delayed.Checks.cart_charged
#print axioms Bamdp.Delayed.Checks.runs_away
#print axioms Bamdp.Delayed.Checks.slow_two
