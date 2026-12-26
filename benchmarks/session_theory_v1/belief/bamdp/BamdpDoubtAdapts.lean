import BamdpGait

/-!
# The plain agent adapts to what living shows, but for a part

Moves known, with chance; pay linear, `|v| = 1` not known, on the body of `BamdpGait`. **The agent** (`plain`): the best by pay plus doubt on its record. On a ball that is: straight at the longest `w` that may still be `v` (`look`), of width `E` (`broad`, `1 + (9/4) d log (1 + N / (4 d)) + 9 log N`). The filter is written at every act, the aim is held for a stride of `K` acts. It isn't told the swing. It has no asking, no schedule and no switch.

**Why** (`look_near`). What is lost at an act is at most the doubt, `2 √E √(a · P a)`, and by the ball's curve also the doubt's square, `2 E / λ`, `λ` the least coverage. The first is paid for by what the act tells and gives the root. The second is small where all is covered, whoever covered it.

**Any body, any world.**
* `root_always`: at most `2 √(E T N) + 2`, `T` (`spent`) `= κ (5/4)^(K-1) (9/8) Y² d log (1 + N / (4 d))`.
* `by_both`, `by_swing`: where the free coverage after `j` acts is `s2 j / c` all round (`Even`), at most `4 E c ∑_j 1 / (E c + s2 j) + 2`, and twice the mean number of acts at which it is thinner (`thin`).
* `beside_any`: with `s2` spread over all `d = 2 m` directions up to `c₀`, at most `171 c₀ E / m + (5/8) κ (5/4)^(K-1) J / m` times what ANY agent lacks in the mean over the prior, Bayes among them. `J = d log (1 + N / (4 d))`. For every `s2 ≥ 0`, and nothing added that grows. So one power of `log N`, and no power of `d`, `Y` or `s2`.

**Bodies.** `wheel_any`: the wheel leaning to all axes, any `s ≥ 0` (nought: a still ball), `N ≥ 8 m`: within `2400 (1 + log N)` of any agent, and 2. `surge_root`: where the swing is along the aim it falls back to the root by itself. `kicked`: kicks of mean nought are strides of two.

## Limits
* **Swing over a part of the directions isn't in `beside_any`, and there the agent is short by a power of `d`** (by hand and drawn, not here). If nothing shows on `k` of the `d` directions, its width still counts the nats of all `d`, and it loses about `(k / 2) √(E / (1 + k / 2)) Y √N` late in life, where `k Y √N` is the order of the floor. That is `√(d / k)` too much, beside the logarithm. Drawn with `k = 2`, `Y = 4`, `N = 1e5`, the swung ones known: `d = 10, 34, 130` lost 12469, 21937, 36552 (that formula: 14984, 22084, 36270); with a width that counts `k` only, 9184, 11492, 13389.
* The constants are far too big to use. On the wheel (`Y = 2 (1 + s)`), floor / drawn / proved, "-" where the bound is over `N` or it wasn't drawn:

  |  `d`, body | `N = 1e4` | `N = 1e6` | `N = 1e8` |
  |---|---|---|---|
  | 2, `s = 0` | 30 / 735 / - | 306 / 10711 / 2.7e5 | 3060 / - / 3.8e6 |
  | 2, `s = 0.1` | 25 / 774 / - | 91 / 10098 / 3.4e5 | 180 / - / 3.3e6 |
  | 2, `s = 1` | 5 / 229 / - | 8 / 369 / 1.2e5 | 11 / - / 2.9e5 |
  | 10, `s = 0` | 148 / 3848 / - | 1530 / 70695 / 8.0e5 | 15300 / - / 1.2e7 |
  | 10, `s = 1` | 72 / 3880 / - | 148 / 25499 / 6.6e5 | 228 / - / 2.3e6 |
  | 34, `s = 1` | 418 / 7747 / - | 1240 / 218490 / - | 2140 / - / 1.3e7 |

  The logarithm sets in at about `N = 2 E d Y² / s⁴` (by hand; the drawn numbers agree).
* The aim must be held for a stride whose keys tell of it (`Strides.told`): with a new aim at each act the keys `a ± s e` needn't. A stride of `K` acts costs `(5/4)^(K-1)` here, which is dear for a long gait.
* Told: `N`, `Y`, `|v| = 1`, the moves, the keys, the way for each aim, when a stride ends. To find the ways is planning, and not here.
* `look` is the exact farthest point of an ellipsoid, and the act the unit ball's. With corners the square of the doubt is lost.
* That kicks by chance spread evenly (`thin` small) isn't shown. The wheel here doesn't slip.
* The floor is over the prior on circles; the agent's own bounds hold in every world.

Not new in kind (from memory, not looked up): the width and the elliptic sum are Abbasi-Yadkori, Pál, Szepesvári 2011; the square of the doubt on a ball is in Rusmevichientong, Tsitsiklis 2010; that free variety makes a logarithm enough is Bastani, Bayati, Khosravi 2017.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace DoubtAdapts
open Ladder LossyMemory HeldPlan NearBest Gait
open Account hiding off

/-! ### The farthest that may be -/

section Far
variable {k : Type*} [Fintype k] [DecidableEq k] {E : ℝ}

/-- What is believed: coverage `P`, and a guess. -/
abbrev Mem (k : Type*) := Matrix k k ℝ × (k → ℝ)

/-- The longest of all that may be, by a doubt as wide as `E`. -/
def Longest (E : ℝ) (ν : Mem k) (w : k → ℝ) : Prop := Belief.energy ν.1 ν.2 w ≤ E ∧ ∀ w', Belief.energy ν.1 ν.2 w' ≤ E → w' ⬝ᵥ w' ≤ w ⬝ᵥ w

lemma longest_ex {ν : Mem k} (hP : ν.1.PosDef) (hE : 0 ≤ E) : ∃ w, Longest E ν w := by
  have c1 : Continuous fun w => Belief.energy ν.1 ν.2 w := by
    simp only [Belief.energy, dotProduct, mulVec]; fun_prop
  have c2 : Continuous fun w : k → ℝ => w ⬝ᵥ w := by simp only [dotProduct]; fun_prop
  have hc : IsCompact {w | Belief.energy ν.1 ν.2 w ≤ E} := by
    refine (isCompact_Icc (a := fun i => ν.2 i - √E * LifeList.width ν.1 (Pi.single i 1)) (b := fun i => ν.2 i + √E * LifeList.width ν.1 (Pi.single i 1))).of_isClosed_subset (isClosed_le c1 continuous_const) fun w hw => ?_
    have h : ∀ i, |ν.2 i - w i| ≤ √E * LifeList.width ν.1 (Pi.single i 1) := fun i => by
      have := (LifeList.off_le hP ν.2 w (Pi.single i 1)).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hw) (Real.sqrt_nonneg _))
      simpa using this
    exact ⟨fun i => by linarith [(abs_le.1 (h i)).2], fun i => by linarith [(abs_le.1 (h i)).1]⟩
  obtain ⟨w, hw, h⟩ := hc.exists_isMaxOn ⟨ν.2, by simpa [Belief.energy] using hE⟩ c2.continuousOn
  exact ⟨w, hw, fun w' hw' => h hw'⟩

open Classical in
/-- **The act**: the best by pay plus doubt, which on a ball is straight at the longest that may be. -/
noncomputable def look (E : ℝ) (ν : Mem k) : Ball k := unit (if h : ∃ w, Longest E ν w then h.choose else 0)

/-- **The doubt at the act, and its square by the ball's curve.** The one is paid for by what the act tells, the other is small where all is covered, whoever covered it. -/
lemma look_near {ν : Mem k} (hP : ν.1.PosDef) (hE : 0 ≤ E) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (hF : Belief.energy ν.1 ν.2 v ≤ E) :
    1 - (look E ν).1 ⬝ᵥ v ≤ 2 * (√E * √((look E ν).1 ⬝ᵥ ν.1 *ᵥ (look E ν).1)) ∧
    ∀ t C : ℝ, 0 ≤ t → 0 ≤ C → (∀ x, t * (x ⬝ᵥ ν.1 *ᵥ x) ≤ C * (x ⬝ᵥ x)) → t * (1 - (look E ν).1 ⬝ᵥ v) ≤ 2 * E * C := by
  classical
  have hex := longest_ex hP hE
  set w := hex.choose with hw
  obtain ⟨w1, w2⟩ : Longest E ν w := hex.choose_spec
  have ha : look E ν = unit w := by rw [look, dite_eq_left hex]
  set a := (look E ν).1 with ha'
  set r := √(w ⬝ᵥ w) with hr
  have r1 : 1 ≤ r := by rw [hr, Real.one_le_sqrt, ← hv]; exact w2 v hF
  have r2 : r ^ 2 = w ⬝ᵥ w := Real.sq_sqrt (dot_nonneg w)
  have aw : ∀ x, w ⬝ᵥ x = r * (a ⬝ᵥ x) := fun x => by
    rw [ha', ha]; change _ = r * (r⁻¹ • w ⬝ᵥ x)
    rw [smul_dotProduct, smul_eq_mul, ← mul_assoc, mul_inv_cancel₀ (by linarith), one_mul]
  have a1 : a ⬝ᵥ w = r := by
    have := aw w; rw [← r2] at this
    exact (mul_left_cancel₀ (by linarith : r ≠ 0) (by linarith : r * (a ⬝ᵥ w) = r * r))
  have two : ∀ x, |x ⬝ᵥ (w - v)| ≤ 2 * (√E * √(x ⬝ᵥ ν.1 *ᵥ x)) := fun x => by
    have h1 := (LifeList.off_le hP ν.2 w x).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt w1) (Real.sqrt_nonneg _))
    have h2 := (LifeList.off_le hP ν.2 v x).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hF) (Real.sqrt_nonneg _))
    rw [show x ⬝ᵥ (w - v) = x ⬝ᵥ (ν.2 - v) - x ⬝ᵥ (ν.2 - w) by simp only [dotProduct_sub]; ring]
    refine (abs_sub _ _).trans ?_
    simp only [LifeList.width] at h1 h2; linarith
  have av : a ⬝ᵥ v ≤ 1 := (abs_le.1 (dot_le (look E ν).2 hv.le)).2
  refine ⟨?_, fun t C ht hC h => ?_⟩
  · have := (abs_le.1 (two a)).2
    rw [dotProduct_sub, a1] at this; linarith
  · set x := w - v with hx
    set D := x ⬝ᵥ x with hD
    have D0 : 0 ≤ D := dot_nonneg x
    have e1 : D = r ^ 2 + 1 - 2 * (r * (a ⬝ᵥ v)) := by
      rw [hD, hx, sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm v w, hv, ← r2, aw v]; ring
    have h1 : 2 * (1 - a ⬝ᵥ v) ≤ D := by nlinarith [sq_nonneg (r - 1), mul_nonneg (sub_nonneg.2 r1) (sub_nonneg.2 av)]
    have q0 := Gaussian.form_nonneg hP x
    have h2 : D ^ 2 ≤ 4 * E * (x ⬝ᵥ ν.1 *ᵥ x) := by
      have h3 := (abs_le.1 (two x)).2
      calc D ^ 2 ≤ (2 * (√E * √(x ⬝ᵥ ν.1 *ᵥ x))) ^ 2 := pow_le_pow_left₀ D0 h3 2
        _ = _ := by rw [mul_pow, mul_pow, Real.sq_sqrt hE, Real.sq_sqrt q0]; ring
    have h4 : t * D ≤ 4 * E * C := by
      rcases D0.eq_or_lt with e | e
      · rw [← e, mul_zero]; positivity
      · refine le_of_mul_le_mul_right ?_ e
        calc t * D * D = t * D ^ 2 := by ring
          _ ≤ t * (4 * E * (x ⬝ᵥ ν.1 *ᵥ x)) := mul_le_mul_of_nonneg_left h2 ht
          _ = 4 * E * (t * (x ⬝ᵥ ν.1 *ᵥ x)) := by ring
          _ ≤ 4 * E * (C * D) := mul_le_mul_of_nonneg_left (h x) (by positivity)
          _ = _ := by ring
    nlinarith [mul_le_mul_of_nonneg_left h1 ht]
end Far

/-! ### The agent, on any body -/

section Life
variable {G U X k : Type*} [Fintype X] [Fintype k] [DecidableEq k] {Q : Map G U X} {φ α : G → U → k → ℝ} {Y E κ : ℝ} {way : G → Ball k → U} {left : G → ℕ} {K N : ℕ} {g₀ : G}

/-- The filter's write: the key of the act and what it paid. The chance in one pay is taken as `Y²`. -/
noncomputable def pen (φ : G → U → k → ℝ) (Y : ℝ) (μ : Mem k) (g : G) (u : U) (y : Bool) : Mem k :=
  (Belief.stepP (Y ^ 2) (φ g u) μ.1, μ.2 + ((if y then Y else -Y) - φ g u ⬝ᵥ μ.2) • Belief.gain (Y ^ 2) μ.1 (φ g u))

/-- The record: the place, the filter, and the filter as it was when the stride began. -/
noncomputable def book (Q : Map G U X) (φ : G → U → k → ℝ) (Y : ℝ) (left : G → ℕ) (h : G × Mem k × Mem k) (u : U) (o : X × Bool) : G × Mem k × Mem k :=
  (Q.go h.1 u o.1, pen φ Y h.2.1 h.1 u o.2, if left h.1 = 0 then pen φ Y h.2.1 h.1 u o.2 else h.2.2)

/-- **The plain agent.** A write at every act, an aim for a stride. It isn't told what swings, nor how long to ask, and has no switch. -/
noncomputable def plain (way : G → Ball k → U) (E : ℝ) (_ : ℕ) (h : G × Mem k × Mem k) : U := way h.1 (look E h.2.2)

/-- What the keys of the way for `a` tell in the direction of a form `M`, over `n` acts. -/
def tells (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (a : Ball k) (M : Matrix k k ℝ) : ℕ → G → ℝ
  | 0, _ => 0
  | n + 1, g => φ g (way g a) ⬝ᵥ M *ᵥ φ g (way g a) + ∑ x, Q.c g (way g a) x * tells Q φ way a M n (Q.go g (way g a) x)

/-- **Strides** of `K` acts. The way for an aim, held for one, tells of the aim as much as the aim itself would, up to `κ`. What else it tells is free. -/
structure Strides (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (left : G → ℕ) (K : ℕ) (κ : ℝ) : Prop where
  lt : ∀ g, left g < K
  tick : ∀ g a x, 0 < Q.c g (way g a) x → 0 < left g → left (Q.go g (way g a) x) + 1 = left g
  fresh : ∀ g a x, 0 < Q.c g (way g a) x → left g = 0 → left (Q.go g (way g a) x) + 1 = K
  told : ∀ g a (M : Matrix k k ℝ), M.PosDef → left g + 1 = K → K * (a.1 ⬝ᵥ M *ᵥ a.1) ≤ κ * tells Q φ way a M K g

/-- What it takes the doubt to be, for a chance of `1 / N` that it ever fails. No word on the body. -/
noncomputable def broad (k : Type*) [Fintype k] (Y : ℝ) (N : ℕ) : ℝ := reach k 0 (3 / 2 * Y) 1 (Y ^ 2 / 4) (Y ^ 2) N

lemma small_sq (S : Small φ Y) (g u) : φ g u ⬝ᵥ φ g u ≤ Y ^ 2 / 4 := by
  have h := S.half g u (unit (φ g u)).1 (unit (φ g u)).2
  set z := φ g u
  rcases (dot_nonneg z).eq_or_lt with e | e
  · rw [← e]; positivity
  · have h0 : 0 < √(z ⬝ᵥ z) := Real.sqrt_pos.2 e
    have h1 : z ⬝ᵥ (unit z).1 = √(z ⬝ᵥ z) := by
      change z ⬝ᵥ ((√(z ⬝ᵥ z))⁻¹ • z) = _
      rw [dotProduct_smul, smul_eq_mul, inv_mul_eq_div, Real.div_sqrt]
    rw [h1, abs_of_pos h0] at h
    calc z ⬝ᵥ z = √(z ⬝ᵥ z) ^ 2 := (Real.sq_sqrt e.le).symm
      _ ≤ (Y / 2) ^ 2 := pow_le_pow_left₀ h0.le h 2
      _ = _ := by ring

variable (S : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1)

/-- Its life in the world `v`. -/
noncomputable abbrev lived (Q : Map G U X) (left : G → ℕ) : Life (G × Mem k × Mem k) U (X × Bool) := life Q S hv.le Prod.fst (book Q φ Y left)

lemma book_memory : Memory (lived S hv Q left) (fun _ _ => 0) (fun _ h a => -φ h.1 a) (Y ^ 2) N (g₀, (1, 0), (1, 0)) (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) where
  P0 := rfl
  m0 := rfl
  writeP n h a o _ _ := by rw [stepP_neg]; rfl
  writem n h a o _ _ := by
    rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
    change h.2.1.2 + ((if o.2 then Y else -Y) - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-(if o.2 then Y else -Y) - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
    congr 2; ring

lemma book_reads : Reads (lived S hv Q left) (fun _ _ => 0) (fun _ h a => -φ h.1 a) N (g₀, (1, 0), (1, 0)) v 0 (3 / 2 * Y) 1 (Y ^ 2 / 4) := by
  have hpr : ∀ n h a, price (lived S hv Q left) (fun _ _ => 0) n h a = -(φ h.1 a ⬝ᵥ v) := fun n h a => by
    simp only [price, add_zero, zero_sub]
    exact congrArg Neg.neg (mean_pay (Q := Q) (b := Prod.fst) (nx := book Q φ Y left) S hv.le h a)
  refine ⟨fun n h a _ => ?_, fun n h a o _ _ => ?_, by rw [hv]; norm_num, fun n h a => by rw [neg_dotProduct_neg]; exact small_sq S _ _⟩
  · rw [hpr, neg_dotProduct, sub_self, abs_zero]
  · rw [hpr, shown, add_zero, zero_sub]
    change |-(if o.2 then Y else -Y) - -(φ h.1 a ⬝ᵥ v)| ≤ _
    have := abs_le.1 (S.half h.1 a v hv.le)
    have hY := S.pos
    split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩

lemma drawn {h : G × Mem k × Mem k} {u : U} {o : X × Bool} (hp : 0 < (lived S hv Q left).p h u o) : 0 < Q.c h.1 u o.1 := by
  refine pos_of_mul_pos_left hp ?_
  have := abs_le.1 (S.one hv.le h.1 u)
  change 0 ≤ (1 + (if o.2 then 1 else -1) * (φ h.1 u ⬝ᵥ v / Y)) / 2
  split_ifs <;> linarith

/-- Whether the filter of the stride's beginning is right. -/
def Right (E : ℝ) (v : k → ℝ) (ν : Mem k) : Prop := Belief.energy ν.1 ν.2 v ≤ E

/-- The held filter beside the one written: within a stride no width falls by more than `(5 / 4) ^ K`. -/
lemma held (H : Strides Q φ way left K κ) (h0 : left g₀ + 1 = K) {n h} (hh : Way (lived S hv Q left) (plain way E) N (g₀, (1, 0), (1, 0)) n h) :
    h.2.2.1.PosDef ∧ h.2.1.1.PosDef ∧ (∀ x, x ⬝ᵥ h.2.2.1 *ᵥ x ≤ (5 / 4) ^ (K - (left h.1 + 1)) * (x ⬝ᵥ h.2.1.1 *ᵥ x)) ∧ (∀ x, x ⬝ᵥ h.2.1.1 *ᵥ x ≤ x ⬝ᵥ x) ∧ (left h.1 + 1 = K → h.2.2 = h.2.1) := by
  have hY : 0 < Y ^ 2 := pow_pos S.pos 2
  induction hh with
  | start => exact ⟨.one, .one, fun x => by simp [h0], fun x => by simp, fun _ => rfl⟩
  | next _ ha hp ih =>
    rename_i n h a o _
    obtain ⟨i1, i2, i3, i4, i5⟩ := ih
    subst ha
    set a := look E h.2.2 with haa
    have hc : 0 < Q.c h.1 (way h.1 a) o.1 := drawn S hv hp
    set f := φ h.1 (way h.1 a) with hf
    set P := h.2.1.1 with hPd
    have hP' : (Belief.stepP (Y ^ 2) f P).PosDef := Belief.stepP_posDef hY i2
    have e1 : ((lived S hv Q left).next h (plain way E n h) o).2.1.1 = Belief.stepP (Y ^ 2) f P := rfl
    have e0 : ((lived S hv Q left).next h (plain way E n h) o).1 = Q.go h.1 (way h.1 a) o.1 := rfl
    have le : ∀ x, x ⬝ᵥ Belief.stepP (Y ^ 2) f P *ᵥ x ≤ x ⬝ᵥ x := fun x => (Gaussian.step_form_le hY i2 x).trans (i4 x)
    by_cases ho : left h.1 = 0
    · have e2 : ((lived S hv Q left).next h (plain way E n h) o).2.2 = ((lived S hv Q left).next h (plain way E n h) o).2.1 := ite_eq_left ho
      have k' := H.fresh _ _ _ hc ho
      rw [e2, e1, e0, k', Nat.sub_self, pow_zero]
      exact ⟨hP', hP', fun x => by rw [one_mul], le, fun _ => rfl⟩
    · have e2 : ((lived S hv Q left).next h (plain way E n h) o).2.2 = h.2.2 := ite_eq_right ho
      have k' := H.tick _ _ _ hc (Nat.pos_of_ne_zero ho)
      have kl := H.lt h.1
      rw [e2, e1, e0, k']
      refine ⟨i1, hP', fun x => ?_, le, fun e => by omega⟩
      have h1 := Gaussian.form_sq_le i2 f x
      have z0 := Gaussian.form_nonneg i2 f
      have z1 : f ⬝ᵥ P *ᵥ f ≤ Y ^ 2 / 4 := (i4 f).trans (small_sq S _ _)
      have x0 := Gaussian.form_nonneg i2 x
      have h2 : x ⬝ᵥ P *ᵥ x ≤ 5 / 4 * (x ⬝ᵥ Belief.stepP (Y ^ 2) f P *ᵥ x) := by
        rw [step_form i2]
        set z := f ⬝ᵥ P *ᵥ f
        set X := x ⬝ᵥ P *ᵥ x
        have s0 : 0 < Y ^ 2 + z := by linarith
        have h3 : (Y ^ 2 + z)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 ≤ 1 / 5 * X := by
          rw [inv_mul_eq_div, div_le_iff₀ s0]
          nlinarith [mul_nonneg x0 (by linarith : 0 ≤ Y ^ 2 - 4 * z)]
        linarith
      have h4 : K - left h.1 = K - (left h.1 + 1) + 1 := by omega
      rw [h4, pow_succ, mul_assoc]
      exact (i3 x).trans (mul_le_mul_of_nonneg_left h2 (by positivity))
/-- Tells of the aim: `Σ |a|²` in the held doubt is paid for by the nats the keys teach, over whole strides. -/
lemma paid_for [Nonempty k] (H : Strides Q φ way left K κ) (hκ : 0 ≤ κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) :
    toll (lived S hv Q left) (plain way E) (fun _ h => (look E h.2.2).1 ⬝ᵥ h.2.2.1 *ᵥ (look E h.2.2).1) N (g₀, (1, 0), (1, 0)) ≤ κ * (5 / 4) ^ (K - 1) * (9 / 8 * Y ^ 2) * nats k (Y ^ 2 / 4) (Y ^ 2) N := by
  have hY : 0 < Y ^ 2 := pow_pos S.pos 2
  set C := κ * (5 / 4) ^ (K - 1) * (9 / 8 * Y ^ 2) with hC
  have C0 : 0 ≤ C := by positivity
  set L := lived S hv Q left with hL
  set e : ℕ → G × Mem k × Mem k → ℝ := fun _ h => (look E h.2.2).1 ⬝ᵥ h.2.2.1 *ᵥ (look E h.2.2).1 with he
  have hB : 0 ≤ Y ^ 2 / 4 := by positivity
  have key : ∀ (n M : ℕ) h, Way L (plain way E) N (g₀, (1, 0), (1, 0)) n h → n = M * K + (left h.1 + 1) →
      toll L (plain way E) e n h + κ * tells Q φ way (look E h.2.2) h.2.2.1 (left h.1 + 1) h.1 ≤ (left h.1 + 1) * e 0 h + C * Gaussian.room (Y ^ 2) (Y ^ 2 / 4) n h.2.1.1 := by
    intro n
    induction n with
    | zero => intro M h _ h1; omega
    | succ n ih =>
      intro M h hh h1
      obtain ⟨i1, i2, i3, i4, i5⟩ := held S hv H h0 hh
      set a := look E h.2.2 with ha
      set u := plain way E n h with hu
      have hu' : u = way h.1 a := rfl
      set f := φ h.1 u with hf
      set z := f ⬝ᵥ h.2.1.1 *ᵥ f with hz
      have z0 : 0 ≤ z := Gaussian.form_nonneg i2 f
      have z1 : z ≤ Y ^ 2 / 4 := (i4 f).trans (small_sq S _ _)
      -- what the key costs in the held doubt
      have c1 : κ * (f ⬝ᵥ h.2.2.1 *ᵥ f) ≤ C * Real.log (1 + z / Y ^ 2) := by
        have a1 : f ⬝ᵥ h.2.2.1 *ᵥ f ≤ (5 / 4) ^ (K - 1) * z := (i3 f).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) (by omega)) z0)
        have a2 : z ≤ 9 / 8 * Y ^ 2 * Real.log (1 + z / Y ^ 2) := by
          have b0 : 0 ≤ z / Y ^ 2 := by positivity
          have b1 : z / Y ^ 2 ≤ 1 / 4 := by rw [div_le_iff₀ hY]; linarith
          have b2 := Real.le_log_one_add_of_nonneg b0
          have b3 : z / Y ^ 2 ≤ 9 / 8 * Real.log (1 + z / Y ^ 2) := by
            refine le_trans ?_ (mul_le_mul_of_nonneg_left b2 (by norm_num))
            rw [← mul_div_assoc, le_div_iff₀ (by linarith)]; nlinarith
          calc z = Y ^ 2 * (z / Y ^ 2) := by rw [mul_comm, div_mul_cancel₀ _ hY.ne']
            _ ≤ Y ^ 2 * (9 / 8 * Real.log (1 + z / Y ^ 2)) := mul_le_mul_of_nonneg_left b3 hY.le
            _ = _ := by ring
        calc κ * (f ⬝ᵥ h.2.2.1 *ᵥ f) ≤ κ * ((5 / 4) ^ (K - 1) * z) := mul_le_mul_of_nonneg_left a1 hκ
          _ ≤ κ * ((5 / 4) ^ (K - 1) * (9 / 8 * Y ^ 2 * Real.log (1 + z / Y ^ 2))) := by gcongr
          _ = _ := by rw [hC]; ring
      have rm := Gaussian.room_step hY (small_sq S h.1 u) i2 n
      set P' := Belief.stepP (Y ^ 2) f h.2.1.1 with hP'
      have n1 : ∀ o, (L.next h u o).2.1.1 = P' := fun _ => rfl
      have n0 : ∀ o, (L.next h u o).1 = Q.go h.1 u o.1 := fun _ => rfl
      have some : ∀ o, 0 < L.p h u o → Way L (plain way E) N (g₀, (1, 0), (1, 0)) n (L.next h u o) := fun o ho => hh.next rfl ho
      have et : toll L (plain way E) e (n + 1) h = e 0 h + ∑ o, L.p h u o * toll L (plain way E) e n (L.next h u o) := rfl
      have rm' : C * Gaussian.room (Y ^ 2) (Y ^ 2 / 4) n P' + κ * (f ⬝ᵥ h.2.2.1 *ᵥ f) ≤ C * Gaussian.room (Y ^ 2) (Y ^ 2 / 4) (n + 1) h.2.1.1 := by
        have := mul_le_mul_of_nonneg_left rm C0; rw [mul_add] at this; linarith
      have avg : ∀ {F : X × Bool → ℝ} {c : ℝ}, (∀ o, 0 < L.p h u o → F o ≤ c) → ∑ o, L.p h u o * F o ≤ c := fun {F c} hF => by
        rw [← Account.one_mean (L := L) h u c]
        refine sum_le_sum fun o _ => ?_
        rcases (L.nn h u o).eq_or_lt with q | q
        · rw [← q, zero_mul, zero_mul]
        · exact mul_le_mul_of_nonneg_left (hF o q) q.le
      have tl : tells Q φ way a h.2.2.1 (left h.1 + 1) h.1 = f ⬝ᵥ h.2.2.1 *ᵥ f + ∑ x, Q.c h.1 u x * tells Q φ way a h.2.2.1 (left h.1) (Q.go h.1 u x) := rfl
      have tm : ∑ x, Q.c h.1 u x * tells Q φ way a h.2.2.1 (left h.1) (Q.go h.1 u x) = ∑ o, L.p h u o * tells Q φ way a h.2.2.1 (left h.1) (L.next h u o).1 :=
        (mean_place (Q := Q) (b := Prod.fst) (nx := book Q φ Y left) S hv.le h u fun x => tells Q φ way a h.2.2.1 (left h.1) (Q.go h.1 u x)).symm
      rcases Nat.eq_zero_or_pos (left h.1) with hl | hl
      · have t0 : ∑ o, L.p h u o * tells Q φ way a h.2.2.1 (left h.1) (L.next h u o).1 = 0 := by rw [hl]; simp [tells]
        have hb : ∑ o, L.p h u o * toll L (plain way E) e n (L.next h u o) ≤ C * Gaussian.room (Y ^ 2) (Y ^ 2 / 4) n P' := avg fun o ho => by
          rcases M with _ | M
          · have : n = 0 := by omega
            subst this
            exact mul_nonneg C0 (Gaussian.room_nonneg hY hB (Belief.stepP_posDef hY i2) 0)
          · have k' := H.fresh _ _ _ (drawn S hv ho) hl
            rw [← hu', ← n0] at k'
            have hs : (M + 1) * K = M * K + K := Nat.succ_mul M K
            have h2 := ih M _ (some o ho) (by omega)
            have h3 := H.told (L.next h u o).1 (look E (L.next h u o).2.2) (L.next h u o).2.2.1 (held S hv H h0 (some o ho)).1 k'
            rw [n1, k'] at h2
            have k2 : ((left (L.next h u o).1 : ℝ)) + 1 = K := by exact_mod_cast k'
            rw [k2] at h2
            simp only [he] at h2 ⊢; linarith
        rw [et, tl, tm, t0, hl]; push_cast; linarith
      · have hold : ∀ o, (L.next h u o).2.2 = h.2.2 := fun o => ite_eq_right hl.ne'
        have hb : ∑ o, L.p h u o * (toll L (plain way E) e n (L.next h u o) + κ * tells Q φ way a h.2.2.1 (left h.1) (L.next h u o).1) ≤ left h.1 * e 0 h + C * Gaussian.room (Y ^ 2) (Y ^ 2 / 4) n P' := avg fun o ho => by
          have k' := H.tick _ _ _ (drawn S hv ho) hl
          rw [← hu', ← n0] at k'
          have h2 := ih M _ (some o ho) (by omega)
          rw [n1, k', hold] at h2
          have k2 : ((left (L.next h u o).1 : ℝ)) + 1 = left h.1 := by exact_mod_cast k'
          rw [k2] at h2
          simpa only [he, hold] using h2
        simp only [mul_add, sum_add_distrib, mul_left_comm _ κ, ← mul_sum] at hb
        rw [et, tl, tm]; push_cast; linarith
  rcases M with _ | M
  · rw [hN, Nat.zero_mul]; exact mul_nonneg C0 (Account.nats_nonneg hY hB 0)
  · have h1 := key N M _ .start (by rw [hN, h0]; exact Nat.succ_mul M K)
    have h2 := H.told g₀ (look E (1, 0)) 1 .one h0
    have h3 := (book_memory S hv (Q := Q) (left := left) (N := N) (g₀ := g₀)).room_le hY (book_reads S hv (Q := Q) (left := left) (N := N) (g₀ := g₀)).key .start
    have k2 : ((left g₀ : ℝ)) + 1 = K := by exact_mod_cast h0
    simp only [Matrix.det_one, Real.log_one, neg_zero, zero_add] at h3
    simp only [he, h0, k2] at h1 h2 ⊢
    linarith [mul_le_mul_of_nonneg_left h3 C0]

lemma one_le_broad (hN : 0 < N) (hY : 0 < Y) : 1 ≤ broad k Y N := by
  have h1 := Account.nats_nonneg (k := k) (pow_pos hY 2) (by positivity : 0 ≤ Y ^ 2 / 4) N
  have h2 : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  rw [broad, reach, one_pow]; exact le_add_of_nonneg_right (by positivity)

open Classical in
/-- One act in all, in the mean, at which the held filter is wrong. -/
lemma seldom [Nonempty k] (H : Strides Q φ way left K κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) (hN0 : 0 < N) :
    toll (lived S hv Q left) (plain way (broad k Y N)) (fun _ h => if Right (broad k Y N) v h.2.2 then 0 else 1) N (g₀, (1, 0), (1, 0)) ≤ 1 := by
  have hY := S.pos
  have hY2 : 0 < Y ^ 2 := pow_pos hY 2
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  set E := broad k Y N with hE
  set L := lived S hv Q left with hL
  set x₀ : G × Mem k × Mem k := (g₀, (1, 0), (1, 0)) with hx
  have Mm := book_memory S hv (Q := Q) (left := left) (N := N) (g₀ := g₀)
  have Rd := book_reads S hv (Q := Q) (left := left) (N := N) (g₀ := g₀)
  set st := stake (fun (_ : ℕ) (h : G × Mem k × Mem k) => h.2.1.1) (fun _ h => h.2.1.2) v 0 (3 / 2 * Y) 1 (Y ^ 2) N with hst
  set bad : ℕ → G × Mem k × Mem k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hb
  have b0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hb]; positivity
  have fails : ∀ n h, Some L N x₀ n h → ¬Right E v h.2.1 → 1 ≤ bad n h := fun n h hh hn => by
    have h1 : E < Belief.energy h.2.1.1 h.2.1.2 v := not_le.1 hn
    have h2 := Mm.nats_le hY2 (by positivity) Rd.key hh
    have h3 : 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 * st n h = Belief.energy h.2.1.1 h.2.1.2 v - 1 ^ 2 + (3 / 2 * Y + 0) ^ 2 / Y ^ 2 * Real.log h.2.1.1.det - 2 * 0 ^ 2 / Y ^ 2 * ((N : ℝ) - n) := by
      rw [hst, stake, ← mul_assoc, show 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 * (Y ^ 2 / (4 * (3 / 2 * Y) ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (3 / 2 * Y + 0) ^ 2 / Y ^ 2)
    have h6 : E = 1 ^ 2 + (3 / 2 * Y + 0) ^ 2 / Y ^ 2 * nats k (Y ^ 2 / 4) (Y ^ 2) N + 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 * Real.log N := by rw [hE, broad, reach]; ring
    have h7 : Real.log N ≤ st n h := by
      have r0 : 0 < 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 := by positivity
      rw [show 2 * (0 : ℝ) ^ 2 / Y ^ 2 * ((N : ℝ) - n) = 0 by ring] at h3
      generalize 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 = r at h3 h6 r0
      generalize (3 / 2 * Y + 0) ^ 2 / Y ^ 2 = q at h3 h4 h6
      exact le_of_mul_le_mul_left (by linarith : r * Real.log N ≤ r * st n h) r0
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hb]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have fair : ∀ n h, Some L N x₀ (n + 1) h → ∀ u, ∑ o, L.p h u o * bad n (L.next h u o) ≤ bad (n + 1) h := fun n h hh u => by
    have h1 := stake_step Mm hY2 (by positivity) le_rfl Rd hh u
    have e1 : ∑ o, L.p h u o * bad n (L.next h u o) = 1 / N * ∑ o, L.p h u o * Real.exp (st n (L.next h u o)) := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hb]; ring
    exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity))
  set e : ℕ → G × Mem k × Mem k → ℝ := fun _ h => if Right E v h.2.2 then 0 else 1 with he
  have key : ∀ (n M : ℕ) h, Way L (plain way E) N x₀ n h → n = M * K + (left h.1 + 1) → toll L (plain way E) e n h ≤ (left h.1 + 1) * e 0 h + M * K * bad n h := by
    intro n
    induction n with
    | zero => intro M h _ h1; omega
    | succ n ih =>
      intro M h hh h1
      set u := plain way E n h with hu
      have hu' : u = way h.1 (look E h.2.2) := rfl
      have n0 : ∀ o, (L.next h u o).1 = Q.go h.1 u o.1 := fun _ => rfl
      have some : ∀ o, 0 < L.p h u o → Way L (plain way E) N x₀ n (L.next h u o) := fun o ho => hh.next rfl ho
      have et : toll L (plain way E) e (n + 1) h = e 0 h + ∑ o, L.p h u o * toll L (plain way E) e n (L.next h u o) := rfl
      have avg : ∀ {c : ℝ}, (∀ o, 0 < L.p h u o → toll L (plain way E) e n (L.next h u o) ≤ c + M * K * bad n (L.next h u o)) → ∑ o, L.p h u o * toll L (plain way E) e n (L.next h u o) ≤ c + M * K * bad (n + 1) h := fun {c} hF => by
        have h2 : ∑ o, L.p h u o * toll L (plain way E) e n (L.next h u o) ≤ ∑ o, L.p h u o * (c + M * K * bad n (L.next h u o)) := sum_le_sum fun o _ => by
          rcases (L.nn h u o).eq_or_lt with q | q
          · rw [← q, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left (hF o q) q.le
        simp only [mul_add, sum_add_distrib, Account.one_mean, mul_left_comm _ ((M : ℝ) * K), ← mul_sum] at h2
        linarith [mul_le_mul_of_nonneg_left (fair n h (some_way hh) u) (by positivity : (0 : ℝ) ≤ M * K)]
      rcases Nat.eq_zero_or_pos (left h.1) with hl | hl
      · have h2 := avg (c := 0) fun o ho => by
          rcases M with _ | M
          · have : n = 0 := by omega
            subst this; simp [toll]
          · have k' := H.fresh _ _ _ (drawn S hv ho) hl
            rw [← hu', ← n0] at k'
            have hs : (M + 1) * K = M * K + K := Nat.succ_mul M K
            have h2 := ih M _ (some o ho) (by omega)
            have k2 : ((left (L.next h u o).1 : ℝ)) + 1 = K := by exact_mod_cast k'
            rw [k2] at h2
            have h3 : e 0 (L.next h u o) ≤ bad n (L.next h u o) := by
              have e4 : (L.next h u o).2.2 = (L.next h u o).2.1 := ite_eq_left hl
              simp only [he, e4]
              split_ifs with hr
              · exact b0 _ _
              · exact fails n _ (some_way (some o ho)) hr
            have := mul_le_mul_of_nonneg_left h3 (Nat.cast_nonneg (α := ℝ) K)
            push_cast; linarith
        rw [et, hl]; simp only [Nat.cast_zero, zero_add]; linarith
      · have hold : ∀ o, (L.next h u o).2.2 = h.2.2 := fun o => ite_eq_right hl.ne'
        have h2 := avg (c := left h.1 * e 0 h) fun o ho => by
          have k' := H.tick _ _ _ (drawn S hv ho) hl
          rw [← hu', ← n0] at k'
          have h2 := ih M _ (some o ho) (by omega)
          have k2 : ((left (L.next h u o).1 : ℝ)) + 1 = left h.1 := by exact_mod_cast k'
          rw [k2] at h2
          simpa only [he, hold] using h2
        rw [et]; push_cast; linarith
  rcases M with _ | M
  · omega
  · have h1 := key N M _ .start (by rw [hN]; simp only [hx, h0]; exact Nat.succ_mul M K)
    have h2 : e 0 x₀ = 0 := ite_eq_left (by simp only [Right, hx, Belief.energy, inv_one, one_mulVec, sub_zero, hv]; exact one_le_broad hN0 hY)
    have h3 : bad N x₀ ≤ 1 / N := mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (by
      simp only [hst, hx, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero, hv]
      norm_num))
    have h4 : (M : ℝ) * K ≤ N := by rw [hN]; push_cast; nlinarith [Nat.cast_nonneg (α := ℝ) K]
    rw [h2, mul_zero, zero_add] at h1
    calc _ ≤ (M : ℝ) * K * bad N x₀ := h1
      _ ≤ M * K * (1 / N) := mul_le_mul_of_nonneg_left h3 (by positivity)
      _ = (M * K) / N := by ring
      _ ≤ 1 := (div_le_one hN').2 h4
lemma to_go {n N : ℕ} (h : n < N) : 0 ≤ (N : ℝ) - (n + 1) := by
  have : ((n + 1 : ℕ) : ℝ) ≤ N := Nat.cast_le.2 h
  push_cast at this; linarith

/-- A toll that only the count of acts sets. -/
lemma toll_count {H A O : Type*} [Fintype O] {L : Life H A O} {π : ℕ → H → A} (f : ℕ → ℝ) : ∀ n h, toll L π (fun n _ => f n) n h = ∑ i ∈ range n, f i
  | 0, _ => rfl
  | n + 1, h => by simp only [toll, toll_count f n, Account.one_mean, sum_range_succ]; ring

/-- `s2` a body shows for nothing, and it has reached every direction, `c` the measure: after `j` acts no width is above `c / (s2 j)`. -/
def Even (s2 c : ℝ) (N : ℕ) (n : ℕ) (h : G × Mem k × Mem k) : Prop := ∀ x, s2 * ((N : ℝ) - (n + 1)) * (x ⬝ᵥ h.2.2.1 *ᵥ x) ≤ c * (x ⬝ᵥ x)

open Classical in
/-- How many acts, in the mean, are taken while the free coverage is thinner than that. -/
noncomputable def thin (S : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (Q : Map G U X) (way : G → Ball k → U) (left : G → ℕ) (E s2 c : ℝ) (N : ℕ) (g₀ : G) : ℝ :=
  toll (lived S hv Q left) (plain way E) (fun n h => if Even s2 c N n h then 0 else 1) N (g₀, (1, 0), (1, 0))

/-- What the nats of the own keys come to, for the aims. -/
noncomputable def spent (k : Type*) [Fintype k] (κ Y : ℝ) (K N : ℕ) : ℝ := κ * (5 / 4) ^ (K - 1) * (9 / 8 * Y ^ 2) * nats k (Y ^ 2 / 4) (Y ^ 2) N

/-- What the plain agent's acts lack in the world `v`. -/
noncomputable def lost (S : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (Q : Map G U X) (α : G → U → k → ℝ) (way : G → Ball k → U) (left : G → ℕ) (N : ℕ) (g₀ : G) : ℝ :=
  toll (lived S hv Q left) (plain way (broad k Y N)) (fun n h => lack α Prod.fst v h (plain way (broad k Y N) n h)) N (g₀, (1, 0), (1, 0))

/-- The way for an aim has it for its part in the ball, wherever the agent takes it. -/
def Aims (S : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (Q : Map G U X) (α : G → U → k → ℝ) (way : G → Ball k → U) (left : G → ℕ) (E : ℝ) (N : ℕ) (g₀ : G) : Prop :=
  ∀ n h, Way (lived S hv Q left) (plain way E) N (g₀, (1, 0), (1, 0)) (n + 1) h → α h.1 (plain way E n h) = (look E h.2.2).1

open Classical in
/-- What the two theorems below share: a bound `f` by the count of acts, and `b` for the doubt of the act, squared. -/
lemma count [Nonempty k] (H : Strides Q φ way left K κ) (hκ : 0 ≤ κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) (hN0 : 0 < N) (hα : Aims S hv Q α way left (broad k Y N) N g₀) {s2 c : ℝ} {f : ℕ → ℝ} (hf : ∀ n < N, 0 ≤ f n) {b : ℝ} (hb : 0 ≤ b)
    (one : ∀ (n : ℕ) (l q : ℝ), n < N → 0 ≤ q → 0 ≤ l → l ≤ 2 → l ≤ 2 * (√(broad k Y N) * √q) → s2 * ((N : ℝ) - (n + 1)) * l ≤ 2 * broad k Y N * c → l ≤ f n + b * q) (hs : 0 ≤ s2) (hc : 0 ≤ c) :
    lost S hv Q α way left N g₀ ≤ ∑ n ∈ range N, f n + b * spent k κ Y K N + 2 + 2 * thin S hv Q way left (broad k Y N) s2 c N g₀ := by
  set E := broad k Y N with hE
  have E1 : 1 ≤ E := one_le_broad hN0 S.pos
  have hn : ∀ {n h}, Way (lived S hv Q left) (plain way E) N (g₀, (1, 0), (1, 0)) n h → n ≤ N := fun hh => by
    induction hh with
    | start => exact le_rfl
    | next _ _ _ ih => omega
  have h1 := toll_le (L := lived S hv Q left) (π := plain way E) (N := N) (h₀ := (g₀, (1, 0), (1, 0))) (e := fun n h => lack α Prod.fst v h (plain way E n h))
    (e' := fun n h => (f n + b * ((look E h.2.2).1 ⬝ᵥ h.2.2.1 *ᵥ (look E h.2.2).1)) + (2 * (if Right E v h.2.2 then 0 else 1) + 2 * (if Even s2 c N n h then 0 else 1))) (fun n h hh => by
      have hlt : n < N := hn hh
      obtain ⟨i1, -⟩ := held S hv H h0 hh
      set a := look E h.2.2 with ha
      have q0 := Gaussian.form_nonneg i1 a.1
      have hd := abs_le.1 (dot_le a.2 hv.le)
      have hl : lack α Prod.fst v h (plain way E n h) = 1 - a.1 ⬝ᵥ v := by rw [lack, hα n h hh]
      rw [hl]
      have p1 := add_nonneg (hf n hlt) (mul_nonneg hb q0)
      by_cases hr : Right E v h.2.2
      · by_cases he : Even s2 c N n h
        · obtain ⟨n1, n2⟩ := look_near i1 (by linarith) hv hr
          have ht : 0 ≤ s2 * ((N : ℝ) - (n + 1)) := mul_nonneg hs (to_go hlt)
          have := one n _ _ hlt q0 (by linarith [hd.2]) (by linarith [hd.1]) n1 (n2 _ c ht hc he)
          simp only [hr, he, ite_true]; linarith
        · simp only [hr, he, ite_true, ite_false]; linarith [hd.1]
      · simp only [hr, ite_false]; split_ifs <;> linarith [hd.1]) N _ .start
  have h2 := paid_for S hv (E := E) H hκ h0 hN
  have h3 := seldom S hv H h0 hN hN0
  rw [toll_add, toll_add, toll_add, toll_count, toll_mul, toll_mul, toll_mul] at h1
  refine h1.trans ?_
  have h4 := mul_le_mul_of_nonneg_left h2 hb
  simp only [thin, spent, ← hE] at h3 ⊢
  linarith

lemma reflect {t c : ℝ} (N : ℕ) : ∑ n ∈ range N, 1 / (c + t * ((N : ℝ) - (n + 1))) = ∑ j ∈ range N, 1 / (c + t * j) := by
  rw [← sum_range_reflect]
  refine sum_congr rfl fun j hj => ?_
  have hj := mem_range.1 hj
  have : ((N - 1 - j : ℕ) : ℝ) = N - (j + 1) := by rw [show N - 1 - j = N - (j + 1) by omega, Nat.cast_sub (by omega)]; push_cast; ring
  rw [this]; congr 3; ring

/-- **The root, on any body, in every world**: whatever swings, along the aim or across it, or nothing. -/
theorem root_always [Nonempty k] (H : Strides Q φ way left K κ) (hκ : 0 < κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) (hN0 : 0 < N) (hα : Aims S hv Q α way left (broad k Y N) N g₀) :
    lost S hv Q α way left N g₀ ≤ 2 * √(broad k Y N * spent k κ Y K N * N) + 2 := by
  classical
  set E := broad k Y N with hE
  have hY := S.pos
  have E1 : 1 ≤ E := one_le_broad hN0 hY
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hJ : 0 < nats k (Y ^ 2 / 4) (Y ^ 2) N := mul_pos hd (Real.log_pos (lt_add_of_pos_right _ (by positivity)))
  have hS : 0 < spent k κ Y K N := by rw [spent]; positivity
  set T := spent k κ Y K N with hT
  set θ := √(E * T / N) with hθ
  have θ0 : 0 < θ := Real.sqrt_pos.2 (by positivity)
  have θ2 : θ ^ 2 = E * T / N := Real.sq_sqrt (by positivity)
  have h := count S hv (s2 := 0) (c := 0) (f := fun _ => θ) (b := E / θ) H hκ.le h0 hN hN0 hα (fun _ _ => θ0.le) (by positivity) (fun n l q _ q0 _ _ hl _ => by
    refine hl.trans ?_
    rw [← hE, ← Real.sqrt_mul (by linarith), show θ + E / θ * q = (θ ^ 2 + E * q) / θ by field_simp, le_div_iff₀ θ0]
    nlinarith [sq_nonneg (θ - √(E * q)), Real.sq_sqrt (mul_nonneg (by linarith : 0 ≤ E) q0)]) le_rfl le_rfl
  have ht : thin S hv Q way left (broad k Y N) 0 0 N g₀ = 0 := by
    have e : (fun (n : ℕ) (h : G × Mem k × Mem k) => if Even 0 0 N n h then (0 : ℝ) else 1) = fun _ _ => 0 := by
      funext n h; exact ite_eq_left (fun x => by simp)
    rw [thin, e, Account.toll_const, mul_zero]
  rw [ht, sum_const, card_range, nsmul_eq_mul, ← hT] at h
  have e1 : E / θ * T = N * θ := by
    rw [div_mul_eq_mul_div, div_eq_iff θ0.ne', mul_assoc, ← sq, θ2]; field_simp
  have e2 : √(E * T * N) = N * θ := by
    rw [show E * T * N = (N * θ) ^ 2 by rw [mul_pow, θ2]; field_simp]; exact Real.sqrt_sq (by positivity)
  rw [e2]; linarith

/-- **The square of the doubt**, where something swings: `A = 2 E c`, `G` any number, in the count only. -/
theorem by_both [Nonempty k] (H : Strides Q φ way left K κ) (hκ : 0 ≤ κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) (hN0 : 0 < N) (hα : Aims S hv Q α way left (broad k Y N) N g₀) {s2 c g : ℝ} (hs : 0 ≤ s2) (hc : 0 < c) (hg : 0 < g) :
    lost S hv Q α way left N g₀ ≤ 4 * broad k Y N * c * ∑ j ∈ range N, 1 / (g + s2 * j) + g / (2 * c) * spent k κ Y K N + 2 + 2 * thin S hv Q way left (broad k Y N) s2 c N g₀ := by
  set E := broad k Y N with hE
  have E1 : 1 ≤ E := one_le_broad hN0 S.pos
  have t0 : ∀ n < N, 0 ≤ s2 * ((N : ℝ) - (n + 1)) := fun n hn => mul_nonneg hs (to_go hn)
  have h := count S hv (s2 := s2) (c := c) (f := fun n => 4 * E * c * (1 / (g + s2 * ((N : ℝ) - (n + 1))))) (b := g / (2 * c)) H hκ h0 hN hN0 hα (fun n hn => by have := t0 n hn; positivity) (by positivity) (fun n l q hn q0 l0 _ hl hl2 => by
    have ht := t0 n hn
    set t := s2 * ((N : ℝ) - (n + 1))
    rw [← hE] at hl hl2
    rw [mul_one_div]
    have b0 : 0 ≤ g / (2 * c) * q := by positivity
    rcases le_total g t with h | h
    · have : l ≤ 4 * E * c / (g + t) := by rw [le_div_iff₀ (by linarith)]; nlinarith
      linarith
    · set θ := 2 * E * c / g with hθ
      have θ0 : 0 < θ := by positivity
      have h1 : θ ≤ 4 * E * c / (g + t) := by rw [hθ, div_le_div_iff₀ hg (by linarith)]; nlinarith [mul_pos (by linarith : 0 < E) hc]
      have h2 : l ≤ θ + E / θ * q := by
        refine hl.trans ?_
        rw [← Real.sqrt_mul (by linarith), show θ + E / θ * q = (θ ^ 2 + E * q) / θ by field_simp, le_div_iff₀ θ0]
        nlinarith [sq_nonneg (θ - √(E * q)), Real.sq_sqrt (mul_nonneg (by linarith : 0 ≤ E) q0)]
      have h3 : E / θ = g / (2 * c) := by rw [hθ]; field_simp
      rw [h3] at h2; linarith) hs hc.le
  rwa [← mul_sum, reflect] at h

/-- The same where the swing is strong: no doubt of the act is counted. -/
theorem by_swing [Nonempty k] (H : Strides Q φ way left K κ) (hκ : 0 ≤ κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) (hN0 : 0 < N) (hα : Aims S hv Q α way left (broad k Y N) N g₀) {s2 c : ℝ} (hs : 0 ≤ s2) (hc : 0 < c) :
    lost S hv Q α way left N g₀ ≤ 4 * broad k Y N * c * ∑ j ∈ range N, 1 / (broad k Y N * c + s2 * j) + 2 + 2 * thin S hv Q way left (broad k Y N) s2 c N g₀ := by
  set E := broad k Y N with hE
  have E1 : 1 ≤ E := one_le_broad hN0 S.pos
  have Ec : 0 < E * c := by positivity
  have t0 : ∀ n < N, 0 ≤ s2 * ((N : ℝ) - (n + 1)) := fun n hn => mul_nonneg hs (to_go hn)
  have h := count S hv (s2 := s2) (c := c) (f := fun n => 4 * E * c * (1 / (E * c + s2 * ((N : ℝ) - (n + 1))))) (b := 0) H hκ h0 hN hN0 hα (fun n hn => by have := t0 n hn; positivity) le_rfl (fun n l q hn q0 l0 l2 _ hl2 => by
    have ht := t0 n hn
    set t := s2 * ((N : ℝ) - (n + 1))
    rw [← hE] at hl2
    rw [mul_one_div, zero_mul, add_zero, le_div_iff₀ (by linarith)]
    nlinarith) hs hc.le
  rw [← mul_sum, reflect, zero_mul, add_zero] at h
  exact h
end Life

/-! ### Against any agent -/

section Any
variable {G U X H' : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {Y s2 c₀ κ : ℝ} {b : H' → G} {nx : H' → U → X × Bool → H'} {way : G → Ball (Fin m × Bool) → U} {left : G → ℕ} {K N : ℕ} {g₀ : G}

/-- **Beside the best there is.** `s2`: how much of a key swings at most, squared; it is spread over all `2 m` directions up to `c₀`, but for `thin`. In every world the plain agent lacks at most `(E, J) / m` times what ANY agent lacks in the mean over the prior, Bayes among them, and 2. For every `s2`, nought too; no switch, nothing added that grows. -/
theorem beside_any (hm : 0 < m) (S : Small φ Y) (H : Strides Q φ way left K κ) (hκ : 0 ≤ κ) (h0 : left g₀ + 1 = K) {M : ℕ} (hN : N = M * K) (hN0 : 0 < N) (hE : m ≤ broad (Fin m × Bool) Y N)
    (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (h2 : 0 ≤ s2) (hs : ∀ g u, (φ g u - α g u) ⬝ᵥ (φ g u - α g u) ≤ s2) (hc : 1 ≤ c₀) {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v = 1) (hA : Aims S hv Q α way left (broad (Fin m × Bool) Y N) N g₀) (σ : ℕ → H' → U) (h₀ : H') :
    lost S hv Q α way left N g₀ ≤ (171 * c₀ * (broad (Fin m × Bool) Y N / m) + 5 / 8 * κ * (5 / 4) ^ (K - 1) * (nats (Fin m × Bool) (Y ^ 2 / 4) (Y ^ 2) N / m)) * lacked hm S Q α b nx σ N h₀
      + 2 + 2 * thin S hv Q way left (broad (Fin m × Bool) Y N) s2 (c₀ * (2 * m * Y ^ 2)) N g₀ := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  have hY := S.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have fl := floor (Q := Q) (b := b) (nx := nx) hm S hα univ (by simpa using hm) (fun g u => (on_all _).trans_le (hs g u)) h2 σ N h₀
  rw [card_univ, Fintype.card_fin] at fl
  set F := lacked hm S Q α b nx σ N h₀ with hF
  have F0 : 0 ≤ F := lacked_nn hm S hα σ N h₀
  set E := broad (Fin m × Bool) Y N with hEd
  set J := nats (Fin m × Bool) (Y ^ 2 / 4) (Y ^ 2) N with hJ
  have J0 : 0 ≤ J := Account.nats_nonneg (pow_pos hY 2) (by positivity) N
  have E1 : 0 < E := hm'.trans_le hE
  set g := 2 * F + 3 / 16 * m * m * Y ^ 2 with hg
  have g0 : 0 < g := by positivity
  set c := c₀ * (2 * m * Y ^ 2) with hcd
  have c0 : 0 < c := by positivity
  set D := ∑ j ∈ range N, 1 / (g + s2 * j) with hD
  have f1 : 3 / 64 * (m * Y) ^ 2 * D ≤ F := by
    refine le_trans (le_of_eq ?_) fl
    rw [hD, mul_sum]; exact sum_congr rfl fun j _ => by rw [mul_one_div]
  have f2 : 4 * E * c * D ≤ 171 * c₀ * (E / m) * F := by
    have e : 4 * E * c * D = 512 / 3 * c₀ * (E / m) * (3 / 64 * (m * Y) ^ 2 * D) := by rw [hcd]; field_simp; ring
    rw [e]
    have := mul_le_mul_of_nonneg_left f1 (by positivity : 0 ≤ 512 / 3 * c₀ * (E / m))
    refine this.trans (mul_le_mul_of_nonneg_right ?_ F0)
    have : 0 ≤ c₀ * (E / m) := by positivity
    nlinarith
  have j0 : 0 ≤ 5 / 8 * κ * (5 / 4) ^ (K - 1) * (J / m) * F := by positivity
  rcases le_total g (E * c) with h | h
  · have h1 := by_swing S hv H hκ h0 hN hN0 hA h2 c0
    rw [← hEd] at h1
    have h3 : ∑ j ∈ range N, 1 / (E * c + s2 * j) ≤ D := sum_le_sum fun j _ => one_div_le_one_div_of_le (by positivity) (by linarith)
    have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 4 * E * c)
    rw [add_mul]; linarith
  · have h1 := by_both S hv H hκ h0 hN hN0 hA h2 c0 g0
    rw [← hEd] at h1
    have h3 : m * m * Y ^ 2 ≤ g / 2 := by
      have a1 : m * (2 * m * Y ^ 2) ≤ E * c := mul_le_mul hE (le_mul_of_one_le_left (by positivity) hc) (by positivity) E1.le
      linarith
    have h4 : g ≤ 20 / 9 * F := by linarith
    have h5 : g / (2 * c) * spent (Fin m × Bool) κ Y K N ≤ 5 / 8 * κ * (5 / 4) ^ (K - 1) * (J / m) * F := by
      have a2 : g / (2 * c) ≤ 20 / 9 * F / (2 * (2 * m * Y ^ 2)) := div_le_div₀ (by positivity) h4 (by positivity) (by
        have := le_mul_of_one_le_left (by positivity : 0 ≤ 2 * m * Y ^ 2) hc; linarith)
      have a3 : 0 ≤ spent (Fin m × Bool) κ Y K N := by rw [spent]; positivity
      refine (mul_le_mul_of_nonneg_right a2 a3).trans (le_of_eq ?_)
      rw [spent, ← hJ]; field_simp; ring
    rw [add_mul]; linarith
end Any
/-! ### Bodies -/

section Bodies
variable {G U X k : Type*} [Fintype X] [Fintype k] [DecidableEq k] {Q : Map G U X} {φ : G → U → k → ℝ} {way : G → Ball k → U} {s Y : ℝ}

lemma form_add (M : Matrix k k ℝ) (a y : k → ℝ) : (a + y) ⬝ᵥ M *ᵥ (a + y) + (a - y) ⬝ᵥ M *ᵥ (a - y) = 2 * (a ⬝ᵥ M *ᵥ a) + 2 * (y ⬝ᵥ M *ᵥ y) := by
  simp only [mulVec_add, mulVec_sub, dotProduct_add, dotProduct_sub, add_dotProduct, sub_dotProduct]; ring

/-- **Nothing free**: the key is the aim. Strides of one act. -/
lemma still (h : ∀ g a, φ g (way g a) = a.1) : Strides Q φ way (fun _ => 0) 1 1 where
  lt _ := one_pos
  tick _ _ _ _ h := absurd h (lt_irrefl _)
  fresh _ _ _ _ _ := rfl
  told g a M _ _ := by simp [tells, h]

/-- **Kicks**: beside the aim a key has `w`, whatever the place holds, and the next `w` is nought in the mean over the draws. Strides of two acts. -/
lemma kicked {left : G → ℕ} {w : G → k → ℝ} (h : ∀ g a, φ g (way g a) = a.1 + w g) (h0 : ∀ g a (i : k), ∑ x, Q.c g (way g a) x * w (Q.go g (way g a) x) i = 0) (lt : ∀ g, left g < 2)
    (tick : ∀ g a x, 0 < Q.c g (way g a) x → 0 < left g → left (Q.go g (way g a) x) + 1 = left g) (fresh : ∀ g a x, 0 < Q.c g (way g a) x → left g = 0 → left (Q.go g (way g a) x) + 1 = 2) : Strides Q φ way left 2 2 where
  lt := lt
  tick := tick
  fresh := fresh
  told g a M hM _ := by
    have e : ∑ x, Q.c g (way g a) x * (a.1 ⬝ᵥ M *ᵥ w (Q.go g (way g a) x)) = 0 := by
      have e1 : ∀ x, Q.c g (way g a) x * (a.1 ⬝ᵥ M *ᵥ w (Q.go g (way g a) x)) = ∑ i, (a.1 ᵥ* M) i * (Q.c g (way g a) x * w (Q.go g (way g a) x) i) := fun x => by
        rw [dotProduct_mulVec, dotProduct, mul_sum]; exact sum_congr rfl fun i _ => by ring
      simp only [e1]; rw [sum_comm]; simp only [← mul_sum, h0, mul_zero, sum_const_zero]
    have h1 : ∀ x, a.1 ⬝ᵥ M *ᵥ a.1 + 2 * (a.1 ⬝ᵥ M *ᵥ w (Q.go g (way g a) x)) ≤ (a.1 + w (Q.go g (way g a) x)) ⬝ᵥ M *ᵥ (a.1 + w (Q.go g (way g a) x)) := fun x => by
      have := Gaussian.form_nonneg hM (w (Q.go g (way g a) x))
      have sy := Gaussian.symm_form hM (w (Q.go g (way g a) x)) a.1
      simp only [mulVec_add, dotProduct_add, add_dotProduct]; linarith
    have h2 := sum_le_sum fun x (_ : x ∈ univ) => mul_le_mul_of_nonneg_left (h1 x) (Q.nn g (way g a) x)
    simp only [mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul, mul_left_comm _ (2 : ℝ), ← mul_sum] at h2
    rw [e] at h2
    have h3 := Gaussian.form_nonneg hM (φ g (way g a))
    simp only [tells, h, mul_zero, sum_const_zero, add_zero] at h3 ⊢
    push_cast; linarith

section Turns
variable [Nonempty k]

lemma lean_even {c : ℕ → k} {j : ℕ} (hj : j % 2 = 0) : lean c j = Pi.single (c (j / 2)) 1 := by rw [lean, ite_eq_left hj, one_smul]
lemma lean_odd {c : ℕ → k} {j : ℕ} (hj : j % 2 = 0) : lean c (j + 1) = -Pi.single (c (j / 2)) 1 := by
  rw [lean, ite_eq_right (by omega), show (j + 1) / 2 = j / 2 by omega]; exact neg_one_smul ℝ (Pi.single (c (j / 2)) 1 : k → ℝ)

/-- Where the wheel is in its stride. -/
def half (j : ℕ) : ℕ := 1 - j % 2

/-- **The wheel**, any lean, to any sides: strides of two acts. -/
lemma wheel_strides (c : ℕ → k) : Strides (wheel k le_rfl zero_le_one) (spoke c s 0) roll half 2 1 where
  lt j := by unfold half; omega
  tick j a x hx h := by cases x <;> simp [wheel, roll, half] at hx h ⊢; omega
  fresh j a x hx h := by cases x <;> simp [wheel, roll, half] at hx h ⊢; omega
  told j a M hM hj := by
    have hj : j % 2 = 0 := by unfold half at hj; omega
    have h := form_add M a.1 (s • (Pi.single (c (j / 2)) 1 : k → ℝ))
    have h1 := Gaussian.form_nonneg hM (s • (Pi.single (c (j / 2)) 1 : k → ℝ))
    simp only [tells, wheel, roll, spoke, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false, sub_zero, one_mul, zero_mul, add_zero, mul_zero, lean_even hj, lean_odd hj, smul_neg, ← sub_eq_add_neg]
    push_cast; linarith

/-- What `j` acts of the lean have shown of `x`. -/
noncomputable def shone (x : k → ℝ) (j : ℕ) : ℝ := ∑ t ∈ range j, x (turnOf k (t / 2)) ^ 2

lemma shone_round (x : k → ℝ) (r : ℕ) : shone x (2 * Fintype.card k * r) = 2 * r * (x ⬝ᵥ x) := by
  have h := congrArg (x ⬝ᵥ ·) (tour_round x r)
  simp only [tour, dotProduct_sum, dotProduct_smul, dotProduct_single, smul_eq_mul, mul_one] at h
  rw [← h, shone]; exact sum_congr rfl fun t _ => by ring

lemma shone_mono (x : k → ℝ) {i j : ℕ} (h : i ≤ j) : shone x i ≤ shone x j := sum_le_sum_of_subset_of_nonneg (range_mono h) fun _ _ _ => sq_nonneg _

variable (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) {E : ℝ} {N : ℕ}

lemma step_inv {P : Matrix k k ℝ} (hP : P.PosDef) (hY0 : 0 < Y ^ 2) (f x : k → ℝ) : x ⬝ᵥ (Belief.stepP (Y ^ 2) f P)⁻¹ *ᵥ x = x ⬝ᵥ P⁻¹ *ᵥ x + (f ⬝ᵥ x) ^ 2 / Y ^ 2 := by
  rw [Belief.stepP_inv hY0 hP, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
  congr 1
  simp only [dotProduct_smul, op_smul_eq_smul, smul_eq_mul]
  rw [dotProduct_comm x f]; ring

/-- One act of the wheel, in numbers. `p`, `q`: the written and the held coverage, along `x`. -/
lemma wheel_step {j j' : ℕ} (e0 : j' = j + 1) (a x : k → ℝ) {p q p' q' : ℝ} (c2 : x ⬝ᵥ x + s ^ 2 / Y ^ 2 * shone x (2 * (j / 2)) ≤ q)
    (c3 : if j % 2 = 0 then p = q else x ⬝ᵥ x + s ^ 2 / Y ^ 2 * shone x (2 * (j / 2)) + (a ⬝ᵥ x + s * x (turnOf k (j / 2))) ^ 2 / Y ^ 2 ≤ p)
    (e1 : p' = p + ((a + s • lean (turnOf k) j) ⬝ᵥ x) ^ 2 / Y ^ 2) (e2 : q' = if half j = 0 then p' else q) :
    x ⬝ᵥ x + s ^ 2 / Y ^ 2 * shone x (2 * (j' / 2)) ≤ q' ∧
      if j' % 2 = 0 then p' = q' else x ⬝ᵥ x + s ^ 2 / Y ^ 2 * shone x (2 * (j' / 2)) + (a ⬝ᵥ x + s * x (turnOf k (j' / 2))) ^ 2 / Y ^ 2 ≤ p' := by
  subst e0
  rcases Nat.mod_two_eq_zero_or_one j with hj | hj
  · rw [ite_eq_right (by unfold half; omega)] at e2
    rw [ite_eq_left hj] at c3
    rw [ite_eq_right (by omega : ¬(j + 1) % 2 = 0), show (j + 1) / 2 = j / 2 by omega, e2]
    refine ⟨c2, ?_⟩
    rw [e1, c3, lean_even hj, add_dotProduct, smul_dotProduct, single_one_dotProduct, smul_eq_mul]
    linarith
  · rw [ite_eq_left (by unfold half; omega)] at e2
    rw [ite_eq_right (by omega)] at c3
    rw [ite_eq_left (by omega : (j + 1) % 2 = 0), show 2 * ((j + 1) / 2) = 2 * (j / 2) + 1 + 1 by omega, e2]
    refine ⟨?_, rfl⟩
    have l1 : lean (turnOf k) j = -(Pi.single (turnOf k (j / 2)) 1 : k → ℝ) := by
      have := lean_odd (c := turnOf k) (j := 2 * (j / 2)) (by omega)
      rwa [show 2 * (j / 2) + 1 = j by omega, show 2 * (j / 2) / 2 = j / 2 by omega] at this
    rw [e1, l1, smul_neg, ← sub_eq_add_neg, sub_dotProduct, smul_dotProduct, single_one_dotProduct, smul_eq_mul]
    have sh : shone x (2 * (j / 2) + 1 + 1) = shone x (2 * (j / 2)) + 2 * x (turnOf k (j / 2)) ^ 2 := by
      rw [shone, sum_range_succ, sum_range_succ, show (2 * (j / 2) + 1) / 2 = j / 2 by omega, show 2 * (j / 2) / 2 = j / 2 by omega, shone]; ring
    rw [sh]
    set q := x (turnOf k (j / 2))
    set z := a ⬝ᵥ x
    have e5 : (z + s * q) ^ 2 / Y ^ 2 + (z - s * q) ^ 2 / Y ^ 2 = 2 * z ^ 2 / Y ^ 2 + s ^ 2 / Y ^ 2 * (2 * q ^ 2) := by ring
    have e6 : 0 ≤ 2 * z ^ 2 / Y ^ 2 := by positivity
    rw [mul_add]; linarith

/-- The wheel's free coverage, read off the belief. -/
lemma wheel_covers {n h} (hh : Way (lived (wheel_small (c := turnOf k) le_rfl zero_le_one hs hY) hv (wheel k le_rfl zero_le_one) half) (plain roll E) N (0, (1, 0), (1, 0)) n h) :
    h.1 + n = N ∧ ∀ x, x ⬝ᵥ x + s ^ 2 / Y ^ 2 * shone x (2 * (h.1 / 2)) ≤ x ⬝ᵥ h.2.2.1⁻¹ *ᵥ x ∧
      if h.1 % 2 = 0 then x ⬝ᵥ h.2.1.1⁻¹ *ᵥ x = x ⬝ᵥ h.2.2.1⁻¹ *ᵥ x else x ⬝ᵥ x + s ^ 2 / Y ^ 2 * shone x (2 * (h.1 / 2)) + ((look E h.2.2).1 ⬝ᵥ x + s * x (turnOf k (h.1 / 2))) ^ 2 / Y ^ 2 ≤ x ⬝ᵥ h.2.1.1⁻¹ *ᵥ x := by
  have S := wheel_small (k := k) (c := turnOf k) (p := 0) le_rfl zero_le_one hs hY
  have hY2 : 0 < Y ^ 2 := pow_pos S.pos 2
  induction hh with
  | start => exact ⟨by simp, fun x => ⟨by simp [shone], by simp⟩⟩
  | next hw ha hp ih =>
    rename_i n h a o
    subst ha
    obtain ⟨i1, i2⟩ := ih
    obtain ⟨-, p2, -⟩ := held S hv (E := E) (wheel_strides (s := s) (turnOf k)) rfl hw
    have hc := drawn S hv hp
    obtain ⟨x', y⟩ := o
    have hx : x' = true := by cases x' <;> simp [wheel, plain, roll] at hc ⊢
    subst hx
    obtain ⟨j, μ, ν⟩ := h
    set f := spoke (turnOf k) s 0 j (roll j (look E ν)) with hf
    have fe : f = (look E ν).1 + s • lean (turnOf k) j := by simp [hf, spoke, roll]
    refine ⟨show j + 1 + n = N by have : j + (n + 1) = N := i1
                                  omega, fun x => ?_⟩
    obtain ⟨c2, c3⟩ := i2 x
    have hs1 := step_inv p2 hY2 f x
    rw [fe] at hs1
    have hl := wheel_step (s := s) (Y := Y) (j := j) (j' := j + 1) rfl (look E ν).1 x c2 c3 (p' := x ⬝ᵥ (Belief.stepP (Y ^ 2) f μ.1)⁻¹ *ᵥ x) (by rw [fe]; exact hs1) rfl
    by_cases hj : half j = 0
    · have hj2 : (j + 1) % 2 = 0 := by unfold half at hj; omega
      simp only [hj, hj2, ite_true] at hl
      have e2 : ((lived S hv (wheel k le_rfl zero_le_one) half).next (j, μ, ν) (plain roll E n (j, μ, ν)) (true, y)).2.2.1 = Belief.stepP (Y ^ 2) f μ.1 := congrArg Prod.fst (ite_eq_left hj)
      refine ⟨by rw [e2]; exact hl.1, ?_⟩
      refine (ite_eq_left (c := (j + 1) % 2 = 0) hj2).mpr ?_
      rw [e2]; rfl
    · have hj2 : ¬(j + 1) % 2 = 0 := by unfold half at hj; omega
      simp only [hj, hj2, ite_false] at hl
      have e2 : ((lived S hv (wheel k le_rfl zero_le_one) half).next (j, μ, ν) (plain roll E n (j, μ, ν)) (true, y)).2.2 = ν := ite_eq_right hj
      refine ⟨by rw [e2]; exact hl.1, ?_⟩
      refine (ite_eq_right (c := (j + 1) % 2 = 0) hj2).mpr ?_
      rw [e2]; exact hl.2

lemma inv_form {P : Matrix k k ℝ} (hP : P.PosDef) {l : ℝ} (x : k → ℝ) (hl : 0 ≤ l) (h : ∀ x, l * (x ⬝ᵥ x) ≤ x ⬝ᵥ P⁻¹ *ᵥ x) : l * (x ⬝ᵥ P *ᵥ x) ≤ x ⬝ᵥ x := by
  have hu : IsUnit P.det := isUnit_iff_ne_zero.2 hP.det_pos.ne'
  have h1 := h (P *ᵥ x)
  rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec, dotProduct_comm (P *ᵥ x) x] at h1
  have q0 := Gaussian.form_nonneg hP x
  set q := x ⬝ᵥ P *ᵥ x
  have h2 : q ^ 2 ≤ (x ⬝ᵥ x) * (P *ᵥ x ⬝ᵥ P *ᵥ x) := by
    have := sum_mul_sq_le_sq_mul_sq univ x (P *ᵥ x)
    simp only [sq] at this ⊢; exact this
  have x0 := dot_nonneg x
  rcases q0.eq_or_lt with e | e
  · rw [← e, mul_zero]; exact x0
  · refine le_of_mul_le_mul_right ?_ e
    calc l * q * q = l * q ^ 2 := by ring
      _ ≤ l * ((x ⬝ᵥ x) * (P *ᵥ x ⬝ᵥ P *ᵥ x)) := mul_le_mul_of_nonneg_left h2 hl
      _ = (x ⬝ᵥ x) * (l * (P *ᵥ x ⬝ᵥ P *ᵥ x)) := by ring
      _ ≤ (x ⬝ᵥ x) * q := mul_le_mul_of_nonneg_left h1 x0

/-- On the wheel the free coverage is never thinner than `s² j / (d Y²)`. -/
lemma wheel_even (g₀ : ℕ) (h₀ : g₀ = 0) : thin (wheel_small (c := turnOf k) le_rfl zero_le_one hs hY) hv (wheel k le_rfl zero_le_one) roll half E (s ^ 2) (Fintype.card k * Y ^ 2) N g₀ = 0 := by
  classical
  subst h₀
  have S := wheel_small (k := k) (c := turnOf k) (p := 0) le_rfl zero_le_one hs hY
  have hY2 : 0 < Y ^ 2 := pow_pos S.pos 2
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  rw [thin]
  refine le_antisymm ?_ (toll_nn (fun n h => by split_ifs <;> simp) _ _)
  refine (toll_le (N := N) (h₀ := (0, (1, 0), (1, 0))) (e' := fun _ _ => 0) (fun n h hh => ?_) N _ .start).trans (by rw [Account.toll_const, mul_zero])
  obtain ⟨c1, c2⟩ := wheel_covers hs hY hv hh
  obtain ⟨p1, -⟩ := held S hv (E := E) (wheel_strides (s := s) (turnOf k)) rfl hh
  refine (ite_eq_left ?_).le
  intro x
  have ej : (N : ℝ) - (n + 1) = h.1 := by rw [← c1]; push_cast; ring
  rw [ej]
  set j := h.1 with hj
  set d := Fintype.card k with hdd
  have key : ∀ x : k → ℝ, s ^ 2 * j / (d * Y ^ 2) * (x ⬝ᵥ x) ≤ x ⬝ᵥ h.2.2.1⁻¹ *ᵥ x := fun x => by
    refine le_trans ?_ (c2 x).1
    set r := j / (2 * d) with hr
    have dp : 0 < 2 * d := by have : 0 < d := Fintype.card_pos
                              omega
    have r1 : 2 * d * r ≤ 2 * (j / 2) := by
      have : 2 * d * r ≤ j := Nat.mul_div_le j (2 * d)
      have : 2 * d * r = 2 * (d * r) := by ring
      omega
    have r2 : (j : ℝ) ≤ 2 * d * (r + 1) := by
      have := (Nat.lt_mul_div_succ j dp).le
      exact_mod_cast this
    have h1 := (shone_round x r).symm.trans_le (shone_mono x r1)
    have x0 := dot_nonneg x
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ s ^ 2 / Y ^ 2)
    have h3 : 2 * (s ^ 2 / Y ^ 2) ≤ 1 := by rw [← mul_div_assoc, div_le_one hY2]; nlinarith
    have h4 : s ^ 2 * j / (d * Y ^ 2) ≤ 1 + s ^ 2 / Y ^ 2 * (2 * r) := by
      have : s ^ 2 * j / (d * Y ^ 2) ≤ s ^ 2 * (2 * d * (r + 1)) / (d * Y ^ 2) := by gcongr
      refine this.trans (le_trans (le_of_eq (?_ : _ = s ^ 2 / Y ^ 2 * (2 * r) + 2 * (s ^ 2 / Y ^ 2))) (by linarith))
      field_simp
    calc _ ≤ (1 + s ^ 2 / Y ^ 2 * (2 * r)) * (x ⬝ᵥ x) := mul_le_mul_of_nonneg_right h4 x0
      _ = x ⬝ᵥ x + s ^ 2 / Y ^ 2 * (2 * r * (x ⬝ᵥ x)) := by ring
      _ ≤ _ := by linarith
  have := inv_form p1 x (by positivity) key
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)] at this
  linarith
end Turns
end Bodies

section Logs
variable {m N : ℕ} {Y : ℝ}

lemma nats_eq (hm : 0 < m) (hY : 0 < Y) : nats (Fin m × Bool) (Y ^ 2 / 4) (Y ^ 2) N = 2 * m * Real.log (1 + N / (8 * m)) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have ed : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp [mul_comm]
  rw [nats, ed]; congr 3; field_simp; ring

/-- `E = 1 + (9 / 4) J + 9 log N`: no `Y` in it, no swing. -/
lemma broad_eq (hm : 0 < m) (hY : 0 < Y) : broad (Fin m × Bool) Y N = 1 + 9 / 4 * (2 * m * Real.log (1 + N / (8 * m))) + 9 * Real.log N := by
  rw [broad, reach, nats_eq hm hY]; field_simp; ring

lemma sizes (hm : 0 < m) (hY : 0 < Y) (hN : 8 * m ≤ N) :
    m ≤ broad (Fin m × Bool) Y N ∧ broad (Fin m × Bool) Y N / m ≤ 1 + 13.5 * Real.log N ∧ nats (Fin m × Bool) (Y ^ 2 / 4) (Y ^ 2) N / m ≤ 2 * Real.log N := by
  have hm' : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hN' : 8 * (m : ℝ) ≤ N := by exact_mod_cast hN
  have x1 : 1 ≤ (N : ℝ) / (8 * m) := by rw [one_le_div (by linarith)]; exact hN'
  have l1 : Real.log 2 ≤ Real.log (1 + N / (8 * m)) := Real.log_le_log two_pos (by linarith)
  have l2 : Real.log (1 + N / (8 * m)) ≤ Real.log N := Real.log_le_log (by linarith) (by
    have : (N : ℝ) / (8 * m) ≤ N / 8 := div_le_div_of_nonneg_left (by linarith) (by norm_num) (by linarith)
    linarith)
  have l3 : 2 / 3 ≤ Real.log 2 := by have := Real.le_log_one_add_of_nonneg zero_le_one; norm_num at this; exact this
  set l := Real.log (1 + N / (8 * m))
  have l0 : 0 ≤ Real.log N := by linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [broad_eq hm hY]; nlinarith
  · rw [broad_eq hm hY, div_le_iff₀ (by linarith)]; nlinarith [mul_nonneg l0 (sub_nonneg.2 hm')]
  · rw [nats_eq hm hY, div_le_iff₀ (by linarith)]; nlinarith
end Logs

section Wheel
variable {m : ℕ} {s Y : ℝ}

/-- **The wheel, any swing or none: one logarithm behind ANY agent.** `s = 0` is a still ball. The plain agent isn't told `s`. In every world, for every `s ≥ 0` and every length of life from four acts a number on. -/
theorem wheel_any (hm : 0 < m) (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) {M N : ℕ} (hN : N = M * 2) (hN8 : 8 * m ≤ N) {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v = 1) {H' : Type*} {b : H' → ℕ} {nx : H' → Bool × Ball (Fin m × Bool) → Bool × Bool → H'} (σ : ℕ → H' → Bool × Ball (Fin m × Bool)) (h₀ : H') :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    lost (wheel_small (c := turnOf (Fin m × Bool)) le_rfl zero_le_one hs hY) hv (wheel _ le_rfl zero_le_one) hub roll half N 0 ≤
      2400 * (1 + Real.log N) * lacked hm (wheel_small (c := turnOf (Fin m × Bool)) le_rfl zero_le_one hs hY) (wheel _ le_rfl zero_le_one) hub b nx σ N h₀ + 2 := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  have S := wheel_small (k := Fin m × Bool) (c := turnOf (Fin m × Bool)) (p := 0) le_rfl zero_le_one hs hY
  obtain ⟨z1, z2, z3⟩ := sizes hm S.pos hN8
  have B := wheel_swing (k := Fin m × Bool) (c := turnOf (Fin m × Bool)) (p := 0) le_rfl zero_le_one hs
  have h := beside_any (Q := wheel (Fin m × Bool) le_rfl zero_le_one) (b := b) (nx := nx) (α := hub) (s2 := s ^ 2) (c₀ := 1) (g₀ := 0) hm S (wheel_strides (s := s) _) zero_le_one rfl hN (by omega) z1 B.ball (sq_nonneg s)
    (fun g u => by rw [← on_all]; exact (lean_on univ le_rfl zero_le_one hs g u).trans (by simp)) le_rfl hv (fun n h _ => rfl) σ h₀
  have ht := wheel_even (k := Fin m × Bool) hs hY hv (E := broad (Fin m × Bool) Y N) (N := N) 0 rfl
  have ed : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp [mul_comm]
  rw [ed] at ht
  rw [one_mul, ht, mul_zero, add_zero] at h
  refine h.trans (add_le_add_left (mul_le_mul_of_nonneg_right ?_ (lacked_nn hm S B.ball σ N h₀)) _)
  have l0 : 0 ≤ Real.log N := Real.log_nonneg (by have : 1 ≤ N := by omega
                                                  exact_mod_cast this)
  norm_num at z2 z3 ⊢
  linarith
end Wheel

/-! ### A swing along the aim -/

section Surge
variable {k : Type*} [Fintype k] [DecidableEq k] {s Y : ℝ}

/-- The reader's `surge` (`review/untilwrong/UntilWrongGait.lean`): strides of two acts with one aim, keys `(1 + s) a` and `(1 - s) a`. The place holds the aim in the midst of a stride. -/
def surge (k : Type*) [Fintype k] : Map (Option (Ball k)) (Ball k) Unit where
  c _ _ _ := 1
  go g u _ := match g with
    | none => some u
    | some _ => none
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- The aim in force. -/
def aim (g : Option (Ball k)) (u : Ball k) : k → ℝ := (g.getD u).1

/-- Its keys. -/
def drive (s : ℝ) (g : Option (Ball k)) (u : Ball k) : k → ℝ := (if g.isSome then 1 - s else 1 + s) • aim g u

lemma drive_small (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) : Small (drive (k := k) s) Y where
  pos := by linarith
  half g u v hv := by
    rw [drive, smul_dotProduct, smul_eq_mul, abs_mul]
    have h1 : |if g.isSome then 1 - s else 1 + s| ≤ 1 + s := by split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩
    have := mul_le_mul h1 (dot_le (g.getD u).2 hv) (abs_nonneg _) (by linarith : (0 : ℝ) ≤ 1 + s)
    rw [aim]; linarith

/-- Between strides, or in the midst of one. -/
def midst (g : Option (Ball k)) : ℕ := if g.isSome then 0 else 1

lemma surge_strides : Strides (surge k) (drive s) (fun _ a => a) midst 2 1 where
  lt g := by unfold midst; split_ifs <;> norm_num
  tick g a x _ h := by cases g <;> simp [midst, surge] at h ⊢
  fresh g a x _ h := by cases g <;> simp [midst, surge] at h ⊢
  told g a M hM h := by
    cases g with
    | some _ => simp [midst] at h
    | none =>
      have := Gaussian.form_nonneg hM a.1
      simp only [tells, surge, drive, aim, univ_unique, sum_singleton, Option.isSome_none, Option.isSome_some, Option.getD_none, Option.getD_some, Bool.false_eq_true, ite_true, ite_false, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
      push_cast; nlinarith [mul_nonneg (sq_nonneg s) this]

/-- **On `surge` it falls back to the root by itself**, the same agent, in every world, for every `s`. -/
theorem surge_root [Nonempty k] (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) {M N : ℕ} (hN : N = M * 2) (hN0 : 0 < N) :
    lost (drive_small hs hY) hv (surge k) aim (fun _ a => a) midst N none ≤ 2 * √(broad k Y N * spent k 1 Y 2 N * N) + 2 := by
  refine root_always _ hv surge_strides one_pos rfl hN hN0 fun n h hh => ?_
  have key : ∀ {n h}, Way (lived (drive_small hs hY) hv (surge k) midst) (plain (fun _ a => a) (broad k Y N)) N (none, (1, 0), (1, 0)) n h → h.1 = none ∨ h.1 = some (look (broad k Y N) h.2.2) := fun hh => by
    induction hh with
    | start => exact .inl rfl
    | next _ ha _ ih =>
      rename_i n h a o _ _
      subst ha
      obtain ⟨g, μ, ν⟩ := h
      cases g with
      | none => exact .inr rfl
      | some a => exact .inl rfl
  rcases key hh with e | e <;> rw [e] <;> rfl
end Surge
end DoubtAdapts
end Bamdp

#print axioms Bamdp.DoubtAdapts.look_near
#print axioms Bamdp.DoubtAdapts.root_always
#print axioms Bamdp.DoubtAdapts.by_both
#print axioms Bamdp.DoubtAdapts.by_swing
#print axioms Bamdp.DoubtAdapts.beside_any
#print axioms Bamdp.DoubtAdapts.kicked
#print axioms Bamdp.DoubtAdapts.wheel_any
#print axioms Bamdp.DoubtAdapts.surge_root
