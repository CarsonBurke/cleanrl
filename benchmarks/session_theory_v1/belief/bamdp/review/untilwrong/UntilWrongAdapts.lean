import BamdpDoubtAdapts
import UntilWrongGaitAgent

/-!
# A reading of `BamdpDoubtAdapts`

* `echo_keeps`: on `echo` the plain agent keeps the root, for every `s`, by `root_always`. `beside_any` says nothing there: what `echo` shows is shown at the old aims only.
* `far_pull`: the longest that may be isn't only within its doubt, it must have doubt: at least `√E` times the coverage in ANY direction. So a wide doubt sends the act off as long as any direction is thin.
* `width_costs`: **what the width costs is the truth.** The same agent on a still ball of `d` directions, in the world of an axis, with any width `E` from `broad` up. With `L` what it lacks and `T = (9/8) Y² nats`: `N (d - 1) ≤ (√(N T / E) + 2 T + 1) (d - 1 + 2 L / Y²)`. So for long lives `L` is at least about `(d - 1) Y √(2 N E / (9 nats))`, which grows by `√E`: a width that counts the nats of `D` directions where `d` are open is `√(D / d)` too dear, and not in the bound only.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace DoubtAdapts
namespace Checks
open Ladder LossyMemory HeldPlan NearBest Gait
open Account hiding off

/-! ### The aim before this one, repeated -/

section Echo
variable {k : Type*} [Fintype k] [DecidableEq k] {s Y : ℝ}
open GaitAgent.Checks

/-- Strides of two acts. -/
def rest (g : Bool × Ball k) : ℕ := if g.1 then 0 else 1

lemma echo_strides : Strides (echo k) (call s) (fun _ a => a) rest 2 1 where
  lt g := by unfold rest; split_ifs <;> norm_num
  tick g a x _ h := by obtain ⟨_ | _, y⟩ := g <;> simp [rest, echo] at h ⊢
  fresh g a x _ h := by obtain ⟨_ | _, y⟩ := g <;> simp [rest, echo] at h ⊢
  told g a M hM h := by
    obtain ⟨_ | _, y⟩ := g
    · have h1 := form_add M a.1 (s • y.1)
      have h2 := Gaussian.form_nonneg hM (s • y.1)
      simp only [tells, echo, call, way, univ_unique, sum_singleton, Bool.false_eq_true, ite_true, ite_false, neg_smul, ← sub_eq_add_neg]
      push_cast; linarith
    · simp [rest] at h

/-- **On `echo` the plain agent keeps the root**, in every world, for every `s`. -/
theorem echo_keeps [Nonempty k] (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) {M N : ℕ} (hN : N = M * 2) (hN0 : 0 < N) (x : Ball k) :
    lost (echo_small hs hY) hv (echo k) (fun _ u => u.1) (fun _ a => a) rest N (false, x) ≤ 2 * √(broad k Y N * spent k 1 Y 2 N * N) + 2 :=
  root_always _ hv echo_strides one_pos rfl hN hN0 fun _ _ _ => rfl
end Echo

/-! ### What a width costs -/

section Pull
variable {k : Type*} [Fintype k] [DecidableEq k] {E : ℝ}

/-- The longest that may be has a doubt of its own. -/
lemma pull {ν : Mem k} (hP : ν.1.PosDef) (hE : 0 < E) {w : k → ℝ} (h : Longest E ν w) (hw : 0 < w ⬝ᵥ w) {e : k → ℝ} (he : e ⬝ᵥ e = 1) : √E * (e ⬝ᵥ ν.1 *ᵥ e) ≤ √(w ⬝ᵥ ν.1 *ᵥ w) := by
  obtain ⟨P, m⟩ := ν
  obtain ⟨h1, h2⟩ := h
  simp only at hP h1 h2 ⊢
  have hu : IsUnit P.det := isUnit_iff_ne_zero.2 hP.det_pos.ne'
  have w0 : w ≠ 0 := fun e => by rw [e] at hw; simp at hw
  have z0 : 0 < w ⬝ᵥ P *ᵥ w := by simpa using hP.dotProduct_mulVec_pos w0
  have hs : 0 < √(w ⬝ᵥ P *ᵥ w) := Real.sqrt_pos.2 z0
  have hs2 := Real.sq_sqrt z0.le
  have hE2 := Real.sq_sqrt hE.le
  set z := √(w ⬝ᵥ P *ᵥ w) with hz
  set s := √E / z with hsd
  have s0 : 0 < s := div_pos (Real.sqrt_pos.2 hE) hs
  have sz : s * z = √E := div_mul_cancel₀ _ hs.ne'
  -- energies, by `P⁻¹`
  have en : ∀ x, Belief.energy P m (m + x) = x ⬝ᵥ P⁻¹ *ᵥ x := fun x => by
    simp only [Belief.energy]
    rw [add_sub_cancel_left]
  have inv : ∀ x, P⁻¹ *ᵥ (P *ᵥ x) = x := fun x => by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have sy : ∀ x y, x ⬝ᵥ P⁻¹ *ᵥ y = y ⬝ᵥ P⁻¹ *ᵥ x := fun x y => Gaussian.symm_form hP.inv y x
  -- it is where it pulls itself
  have still : w = m + s • P *ᵥ w := by
    set c := m + s • P *ᵥ w with hc
    have c1 : Belief.energy P m c ≤ E := by
      rw [hc, en, mulVec_smul, inv, dotProduct_smul, smul_dotProduct, dotProduct_comm (P *ᵥ w) w, smul_eq_mul, smul_eq_mul, ← hs2, ← hE2, ← sz]
      exact le_of_eq (by ring)
    have c2 := h2 c c1
    have c3 : w ⬝ᵥ w ≤ w ⬝ᵥ c := by
      have a1 := (abs_le.1 ((LifeList.off_le hP m w w).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt h1) (Real.sqrt_nonneg _)))).1
      simp only [LifeList.width] at a1
      rw [← hz, dotProduct_sub] at a1
      rw [hc, dotProduct_add, dotProduct_smul, smul_eq_mul, ← hs2]
      nlinarith
    have c4 : (c - w) ⬝ᵥ (c - w) ≤ 0 := by
      simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm c w]; linarith
    exact (sub_eq_zero.1 (dotProduct_self_eq_zero.1 (le_antisymm c4 (dot_nonneg _)))).symm
  -- a mirror within what may be
  have mir : ∀ x, w ⬝ᵥ x ≠ 0 → s * (x ⬝ᵥ x) ≤ x ⬝ᵥ P⁻¹ *ᵥ x := fun x hx => by
    have x0 : x ≠ 0 := fun e => hx (by simp [e])
    have B0 : 0 < x ⬝ᵥ P⁻¹ *ᵥ x := by simpa using hP.inv.dotProduct_mulVec_pos x0
    set B := x ⬝ᵥ P⁻¹ *ᵥ x with hB
    set A := w ⬝ᵥ x with hA
    set t := -(2 * s * A / B) with ht
    have tB : t * B = -(2 * s * A) := by rw [ht]; field_simp
    have e1 : (s • P *ᵥ w) ⬝ᵥ P⁻¹ *ᵥ x = s * A := by
      rw [sy, mulVec_smul, inv, dotProduct_smul, smul_eq_mul, dotProduct_comm]
    have e2 : Belief.energy P m (w + t • x) = Belief.energy P m w := by
      have a1 : w + t • x = m + (s • P *ᵥ w + t • x) := by rw [← add_assoc, ← still]
      have a2 : Belief.energy P m w = (s • P *ᵥ w) ⬝ᵥ P⁻¹ *ᵥ (s • P *ᵥ w) := by rw [← en, ← still]
      rw [a1, en, a2, mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, sy (t • x) (s • P *ᵥ w)]
      simp only [mulVec_smul P⁻¹ t, dotProduct_smul t, smul_dotProduct t, smul_eq_mul, e1, ← hB]
      linear_combination t * tB
    have e3 := h2 (w + t • x) (e2.trans_le h1)
    simp only [add_dotProduct, dotProduct_add, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x w, ← hA] at e3
    have e4 : 2 * t * A + t ^ 2 * (x ⬝ᵥ x) ≤ 0 := by linarith
    have e5 : (2 * t * A + t ^ 2 * (x ⬝ᵥ x)) * B ^ 2 = 4 * s * A ^ 2 * (s * (x ⬝ᵥ x) - B) := by
      linear_combination (2 * A * B + (x ⬝ᵥ x) * (t * B - 2 * s * A)) * tB
    have A2 : 0 < A ^ 2 := by positivity
    have e6 : 4 * s * A ^ 2 * (s * (x ⬝ᵥ x) - B) ≤ 0 := e5 ▸ mul_nonpos_of_nonpos_of_nonneg e4 (sq_nonneg B)
    by_contra hh
    have : 0 < 4 * s * A ^ 2 * (s * (x ⬝ᵥ x) - B) := by have := sub_pos.2 (not_le.1 hh); positivity
    linarith
  have all : ∀ x, s * (x ⬝ᵥ x) ≤ x ⬝ᵥ P⁻¹ *ᵥ x := fun x => by
    by_cases hx : w ⬝ᵥ x = 0
    · by_contra hh
      set g := s * (x ⬝ᵥ x) - x ⬝ᵥ P⁻¹ *ᵥ x with hg
      have g0 : 0 < g := sub_pos.2 (not_le.1 hh)
      set b := w ⬝ᵥ P⁻¹ *ᵥ w with hb
      have b0 : 0 ≤ b := Gaussian.form_nonneg hP.inv w
      set t := √(g / (b + 1)) with ht
      have t0 : 0 < t := Real.sqrt_pos.2 (by positivity)
      have t2 : t ^ 2 * (b + 1) = g := by rw [ht, Real.sq_sqrt (by positivity)]; field_simp
      have one := fun (r : ℝ) (hr : r ≠ 0) => mir (x + r • w) (by rw [dotProduct_add, hx, zero_add, dotProduct_smul, smul_eq_mul]; exact mul_ne_zero hr hw.ne')
      have p1 := one t t0.ne'
      have p2 := one (-t) (neg_ne_zero.2 t0.ne')
      simp only [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x w, hx, sy x w, ← hb] at p1 p2
      have : 0 < s * (t ^ 2 * (w ⬝ᵥ w)) := by positivity
      nlinarith
    · exact mir x hx
  have a1 := all (P *ᵥ e)
  rw [inv, dotProduct_comm (P *ᵥ e) e] at a1
  have p0 : 0 < e ⬝ᵥ P *ᵥ e := by
    have : e ≠ 0 := fun h => by rw [h] at he; simp at he
    simpa using hP.dotProduct_mulVec_pos this
  set p := e ⬝ᵥ P *ᵥ e
  have a2 : p ^ 2 ≤ P *ᵥ e ⬝ᵥ P *ᵥ e := by
    have := sum_mul_sq_le_sq_mul_sq univ e (P *ᵥ e)
    have h3 : (∑ i, e i ^ 2) = 1 := by rw [← he]; exact sum_congr rfl fun i _ => sq (e i)
    rw [h3, one_mul] at this
    simpa only [p, dotProduct, sq] using this
  have a3 : s * p ≤ 1 := by
    have := mul_le_mul_of_nonneg_left a2 s0.le
    by_contra hh
    nlinarith [mul_pos p0 (sub_pos.2 (not_le.1 hh))]
  calc √E * p = s * p * z := by rw [← sz]; ring
    _ ≤ 1 * z := mul_le_mul_of_nonneg_right a3 hs.le
    _ = z := one_mul z

/-- **The act has doubt while any direction has.** `e` any direction, `a` the act; the filter right. -/
lemma far_pull {ν : Mem k} (hP : ν.1.PosDef) (hE : 0 < E) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (hF : Belief.energy ν.1 ν.2 v ≤ E) {e : k → ℝ} (he : e ⬝ᵥ e = 1) :
    √E * (e ⬝ᵥ ν.1 *ᵥ e) ≤ √((look E ν).1 ⬝ᵥ ν.1 *ᵥ (look E ν).1) + 2 * √E * ((look E ν).1 ⬝ᵥ ν.1 *ᵥ (look E ν).1) := by
  classical
  have hex := longest_ex hP hE.le
  set w := hex.choose with hw
  have hl : Longest E ν w := hex.choose_spec
  have ha : look E ν = unit w := by rw [look, dite_eq_left hex]
  set a := (look E ν).1 with ha'
  set r := √(w ⬝ᵥ w) with hr
  have r1 : 1 ≤ r := by rw [hr, Real.one_le_sqrt, ← hv]; exact hl.2 v hF
  have r2 : r ^ 2 = w ⬝ᵥ w := Real.sq_sqrt (dot_nonneg w)
  have wa : w = r • a := by
    rw [ha', ha]; change w = r • r⁻¹ • w
    rw [smul_smul, mul_inv_cancel₀ (by linarith), one_smul]
  have a1 : a ⬝ᵥ w = r := by
    have h : r * (a ⬝ᵥ w) = r * r := by rw [← smul_eq_mul, ← smul_dotProduct, ← wa, ← r2, sq]
    exact mul_left_cancel₀ (by linarith : r ≠ 0) h
  have q0 := Gaussian.form_nonneg hP a
  set y := a ⬝ᵥ ν.1 *ᵥ a with hy
  have h1 := pull hP hE hl (by rw [← r2]; positivity) he
  have h2 : √(w ⬝ᵥ ν.1 *ᵥ w) = r * √y := by
    conv_lhs => rw [wa]
    rw [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.sqrt_mul (by positivity), Real.sqrt_mul_self (by linarith)]
  have h3 : r ≤ 1 + 2 * (√E * √y) := by
    have b1 := (abs_le.1 ((LifeList.off_le hP ν.2 w a).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hl.1) (Real.sqrt_nonneg _)))).1
    have b2 := (abs_le.1 ((LifeList.off_le hP ν.2 v a).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hF) (Real.sqrt_nonneg _)))).2
    have b3 := (abs_le.1 (dot_le (look E ν).2 hv.le)).2
    simp only [LifeList.width] at b1 b2
    rw [dotProduct_sub] at b1 b2
    rw [a1] at b1; linarith
  rw [h2] at h1
  have h4 := mul_le_mul_of_nonneg_right h3 (Real.sqrt_nonneg y)
  have h5 := Real.mul_self_sqrt q0
  calc _ ≤ r * √y := h1
    _ ≤ (1 + 2 * (√E * √y)) * √y := h4
    _ = √y + 2 * √E * (√y * √y) := by ring
    _ = _ := by rw [h5]
end Pull

section Width
variable {k : Type*} [Fintype k] [DecidableEq k] {Y E : ℝ} {N : ℕ}

/-- One place, and it stays. -/
def spot (k : Type*) [Fintype k] : Map Unit (Ball k) Unit where
  c _ _ _ := 1
  go _ _ _ := ()
  nn _ _ _ := zero_le_one
  one _ _ := by simp

lemma spot_small (hY : 2 ≤ Y) : Small (fun (_ : Unit) (a : Ball k) => a.1) Y where
  pos := by linarith
  half _ u _ hv := (dot_le u.2 hv).trans (by linarith)

lemma spot_strides : Strides (spot k) (fun _ a => a.1) (fun _ a => a) (fun _ => 0) 1 1 := still fun _ _ => rfl

variable (hY : 2 ≤ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1)

/-- The plain agent's life on the still ball. -/
noncomputable abbrev calm : Life (Unit × Mem k × Mem k) (Ball k) (Unit × Bool) := lived (spot_small hY) hv (spot k) fun _ => 0
abbrev born : Unit × Mem k × Mem k := ((), (1, 0), (1, 0))
noncomputable abbrev wide (E : ℝ) : ℕ → Unit × Mem k × Mem k → Ball k := plain (fun _ a => a) E

lemma avg {H A O : Type*} [Fintype O] (L : Life H A O) (h : H) (u : A) {F : O → ℝ} {c : ℝ} (hF : ∀ o, 0 < L.p h u o → F o ≤ c) : ∑ o, L.p h u o * F o ≤ c := by
  rw [← Account.one_mean (L := L) h u c]
  refine sum_le_sum fun o _ => ?_
  rcases (L.nn h u o).eq_or_lt with q | q
  · rw [← q, zero_mul, zero_mul]
  · exact mul_le_mul_of_nonneg_left (hF o q) q.le

open Classical in
/-- `seldom` with any width from `broad` up. -/
lemma rare [Nonempty k] (hN0 : 0 < N) (hE : broad k Y N ≤ E) :
    toll (calm hY hv) (wide E) (fun _ h => if Right E v h.2.2 then 0 else 1) N born ≤ 1 := by
  have S := spot_small (k := k) hY
  have hY0 := S.pos
  have hY2 : 0 < Y ^ 2 := pow_pos hY0 2
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  set L := calm hY hv with hL
  have Mm := book_memory S hv (Q := spot k) (left := fun _ => 0) (N := N) (g₀ := ())
  have Rd := book_reads S hv (Q := spot k) (left := fun _ => 0) (N := N) (g₀ := ())
  set st := stake (fun (_ : ℕ) (h : Unit × Mem k × Mem k) => h.2.1.1) (fun _ h => h.2.1.2) v 0 (3 / 2 * Y) 1 (Y ^ 2) N with hst
  set bad : ℕ → Unit × Mem k × Mem k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hb
  have b0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hb]; positivity
  have fails : ∀ n h, Some L N born n h → ¬Right E v h.2.1 → 1 ≤ bad n h := fun n h hh hn => by
    have h1 : broad k Y N < Belief.energy h.2.1.1 h.2.1.2 v := hE.trans_lt (not_le.1 hn)
    have h2 := Mm.nats_le hY2 (by positivity) Rd.key hh
    have h3 : 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 * st n h = Belief.energy h.2.1.1 h.2.1.2 v - 1 ^ 2 + (3 / 2 * Y + 0) ^ 2 / Y ^ 2 * Real.log h.2.1.1.det - 2 * 0 ^ 2 / Y ^ 2 * ((N : ℝ) - n) := by
      rw [hst, stake, ← mul_assoc, show 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 * (Y ^ 2 / (4 * (3 / 2 * Y) ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (3 / 2 * Y + 0) ^ 2 / Y ^ 2)
    have h6 : broad k Y N = 1 ^ 2 + (3 / 2 * Y + 0) ^ 2 / Y ^ 2 * nats k (Y ^ 2 / 4) (Y ^ 2) N + 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 * Real.log N := by rw [broad, reach]; ring
    have h7 : Real.log N ≤ st n h := by
      have r0 : 0 < 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 := by positivity
      rw [show 2 * (0 : ℝ) ^ 2 / Y ^ 2 * ((N : ℝ) - n) = 0 by ring] at h3
      generalize 4 * (3 / 2 * Y) ^ 2 / Y ^ 2 = r at h3 h6 r0
      generalize (3 / 2 * Y + 0) ^ 2 / Y ^ 2 = q at h3 h4 h6
      exact le_of_mul_le_mul_left (by linarith : r * Real.log N ≤ r * st n h) r0
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hb]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have fair : ∀ n h, Some L N born (n + 1) h → ∀ u, ∑ o, L.p h u o * bad n (L.next h u o) ≤ bad (n + 1) h := fun n h hh u => by
    have h1 := stake_step Mm hY2 (by positivity) le_rfl Rd hh u
    have e1 : ∑ o, L.p h u o * bad n (L.next h u o) = 1 / N * ∑ o, L.p h u o * Real.exp (st n (L.next h u o)) := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hb]; ring
    exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity))
  have key : ∀ n h, Way L (wide E) N born n h → toll L (wide E) (fun _ h => if Right E v h.2.2 then 0 else 1) n h ≤ n * bad n h := fun n => by
    induction n with
    | zero => intro h _; simp [toll]
    | succ n ih =>
      intro h hh
      have h1 : (if Right E v h.2.2 then (0 : ℝ) else 1) ≤ bad (n + 1) h := by
        rw [(held S hv (E := E) spot_strides rfl hh).2.2.2.2 rfl]
        split_ifs with hr
        · exact b0 _ _
        · exact fails _ _ (some_way hh) hr
      have h2 := avg L h (wide E n h) (F := fun o => toll L (wide E) (fun _ h => if Right E v h.2.2 then 0 else 1) n (L.next h (wide E n h) o) - n * bad n (L.next h (wide E n h) o)) (c := 0) fun o ho => sub_nonpos.2 (ih _ (hh.next rfl ho))
      simp only [mul_sub, sum_sub_distrib, mul_left_comm _ (n : ℝ), ← mul_sum] at h2
      have h3 := mul_le_mul_of_nonneg_left (fair n h (some_way hh) (wide E n h)) (Nat.cast_nonneg (α := ℝ) n)
      simp only [toll]; push_cast; linarith
  have h3 : bad N born ≤ 1 / N := mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (by
    simp only [hst, born, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero, hv]
    norm_num))
  calc _ ≤ N * bad N born := key N _ .start
    _ ≤ N * (1 / N) := mul_le_mul_of_nonneg_left h3 hN'.le
    _ = 1 := by field_simp

variable {i₀ : k}

/-- How thinly the directions beside the axis `i₀` are covered, summed. -/
def thinly (i₀ : k) (h : Unit × Mem k × Mem k) : ℝ := ∑ i ∈ univ.erase i₀, (Pi.single i 1 : k → ℝ) ⬝ᵥ h.2.2.1 *ᵥ Pi.single i 1

/-- What is known of a direction comes from acts that aim off, so little is known for little lost. -/
lemma little_known (hv : (Pi.single i₀ 1 : k → ℝ) ⬝ᵥ Pi.single i₀ 1 = 1) {θ : ℝ} : ∀ n h, Way (calm hY hv) (wide E) N born n h →
    n * (∑ i ∈ univ.erase i₀, (2 * θ - θ ^ 2 * ((Pi.single i 1 : k → ℝ) ⬝ᵥ h.2.2.1⁻¹ *ᵥ Pi.single i 1))) - θ ^ 2 * n * (2 / Y ^ 2) * toll (calm hY hv) (wide E) (fun _ h => 1 - (look E h.2.2).1 i₀) n h ≤
      toll (calm hY hv) (wide E) (fun _ h => thinly i₀ h) n h := fun n => by
  have S := spot_small (k := k) hY
  have hY2 : 0 < Y ^ 2 := pow_pos S.pos 2
  induction n with
  | zero => intro h _; simp [toll]
  | succ n ih =>
    intro h hh
    obtain ⟨p1, -, -, -, p5⟩ := held S hv (E := E) spot_strides rfl hh
    set L := calm hY hv
    set a := look E h.2.2 with ha
    set lose : ℕ → Unit × Mem k × Mem k → ℝ := fun _ h => 1 - (look E h.2.2).1 i₀ with hlose
    set q := ∑ i ∈ univ.erase i₀, (2 * θ - θ ^ 2 * ((Pi.single i 1 : k → ℝ) ⬝ᵥ h.2.2.1⁻¹ *ᵥ Pi.single i 1)) with hq
    -- each is as thin as little is known
    have h1 : q ≤ thinly i₀ h := sum_le_sum fun i _ => by
      have hu : IsUnit h.2.2.1.det := isUnit_iff_ne_zero.2 p1.det_pos.ne'
      set x : k → ℝ := Pi.single i 1
      have xx : x ⬝ᵥ x = 1 := by simp [x]
      have b1 := Gaussian.form_nonneg p1 (θ • h.2.2.1⁻¹ *ᵥ x - x)
      have b2 : h.2.2.1 *ᵥ (θ • h.2.2.1⁻¹ *ᵥ x - x) = θ • x - h.2.2.1 *ᵥ x := by
        rw [mulVec_sub, mulVec_smul, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
      have b3 : (h.2.2.1⁻¹ *ᵥ x) ⬝ᵥ (h.2.2.1 *ᵥ x) = 1 := by
        rw [Gaussian.symm_form p1, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec, xx]
      rw [b2] at b1
      simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, xx, b3, dotProduct_comm (h.2.2.1⁻¹ *ᵥ x) x] at b1
      linarith
    -- one act tells of them no more than it loses
    have h2 : ∑ i ∈ univ.erase i₀, a.1 i ^ 2 ≤ 2 * lose 0 h := by
      have c1 := a.2
      have c2 : a.1 ⬝ᵥ a.1 = a.1 i₀ ^ 2 + ∑ i ∈ univ.erase i₀, a.1 i ^ 2 := by
        rw [add_sum_erase _ (fun i => a.1 i ^ 2) (mem_univ i₀)]; exact sum_congr rfl fun i _ => (sq _).symm
      have : lose 0 h = 1 - a.1 i₀ := rfl
      nlinarith [sq_nonneg (1 - a.1 i₀)]
    have h3 : ∀ o, ∑ i ∈ univ.erase i₀, (2 * θ - θ ^ 2 * ((Pi.single i 1 : k → ℝ) ⬝ᵥ (L.next h (wide E n h) o).2.2.1⁻¹ *ᵥ Pi.single i 1)) = q - θ ^ 2 / Y ^ 2 * ∑ i ∈ univ.erase i₀, a.1 i ^ 2 := fun o => by
      have e1 : (L.next h (wide E n h) o).2.2.1 = Belief.stepP (Y ^ 2) a.1 h.2.1.1 := rfl
      rw [e1, ← p5 rfl, hq, mul_sum, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      have : Nonempty k := ⟨i⟩
      rw [step_inv p1 hY2, dotProduct_single, mul_one]; ring
    have h4 := avg L h (wide E n h) (F := fun o => n * q - θ ^ 2 * n / Y ^ 2 * ∑ i ∈ univ.erase i₀, a.1 i ^ 2 - θ ^ 2 * n * (2 / Y ^ 2) * toll L (wide E) lose n (L.next h (wide E n h) o) - toll L (wide E) (fun _ h => thinly i₀ h) n (L.next h (wide E n h) o)) (c := 0) fun o ho => by
      have := ih _ (hh.next rfl ho)
      rw [h3 o] at this
      refine sub_nonpos.2 (le_trans (le_of_eq ?_) this); ring
    simp only [mul_sub, sum_sub_distrib, Account.one_mean, mul_left_comm _ (θ ^ 2 * n * (2 / Y ^ 2)), ← mul_sum] at h4
    have h5 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ θ ^ 2 * n / Y ^ 2)
    have h6 : ∀ n h, 0 ≤ lose n h := fun _ h => by
      have := (abs_le.1 (dot_le (look E h.2.2).2 hv.le)).2
      rw [dotProduct_single, mul_one] at this; exact sub_nonneg.2 this
    have h7 : 0 ≤ θ ^ 2 * (2 / Y ^ 2) * (lose n h + ∑ o, L.p h (wide E n h) o * toll L (wide E) lose n (L.next h (wide E n h) o)) :=
      mul_nonneg (by positivity) (add_nonneg (h6 n h) (sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (toll_nn h6 _ _)))
    have h8 : lose 0 h = lose n h := rfl
    rw [h8] at h5
    have h9 : θ ^ 2 * n / Y ^ 2 * (2 * lose n h) = θ ^ 2 * n * (2 / Y ^ 2) * lose n h := by ring
    simp only [toll]; push_cast
    linarith

/-- **What the width costs is the truth.** The plain agent, any width from `broad` up, on a still ball of `d` directions, in the world of an axis. `L`: what its acts lack in the mean. -/
theorem width_costs [Nontrivial k] (hv : (Pi.single i₀ 1 : k → ℝ) ⬝ᵥ Pi.single i₀ 1 = 1) (hN0 : 0 < N) (hE : broad k Y N ≤ E) :
    let L := toll (calm hY hv) (wide E) (fun n h => lack (fun (_ : Unit) (a : Ball k) => a.1) Prod.fst (Pi.single i₀ 1) h (wide E n h)) N born
    let T := 9 / 8 * Y ^ 2 * nats k (Y ^ 2 / 4) (Y ^ 2) N
    N * ((Fintype.card k : ℝ) - 1) ≤ (√(N * T / E) + 2 * T + 1) * ((Fintype.card k : ℝ) - 1 + 2 / Y ^ 2 * L) := by
  classical
  intro L T
  have S := spot_small (k := k) hY
  have hY0 := S.pos
  have hY2 : 0 < Y ^ 2 := pow_pos hY0 2
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have E1 : 1 ≤ E := (one_le_broad hN0 hY0).trans hE
  have E0 : 0 < E := by linarith
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have T0 : 0 < T := mul_pos (by positivity) (mul_pos hd (Real.log_pos (lt_add_of_pos_right _ (by positivity))))
  set D : ℝ := (Fintype.card k : ℝ) - 1 with hD
  have D0 : 0 < D := sub_pos.2 (by exact_mod_cast Fintype.one_lt_card)
  have cD : ((univ.erase i₀).card : ℝ) = D := by rw [card_erase_of_mem (mem_univ _), card_univ, Nat.cast_sub Fintype.card_pos, Nat.cast_one]
  have eL : L = toll (calm hY hv) (wide E) (fun _ h => 1 - (look E h.2.2).1 i₀) N born := by
    simp only [L]; congr 1; funext n h; simp [lack, plain]
  have L0 : 0 ≤ L := toll_nn (fun n h => sub_nonneg.2 (abs_le.1 (dot_le (wide E n h).2 hv.le)).2) _ _
  -- from above
  set b := √(T / (N * E)) with hb
  have b0 : 0 < b := Real.sqrt_pos.2 (by positivity)
  have b2 : b ^ 2 = T / (N * E) := Real.sq_sqrt (by positivity)
  have up := toll_le (L := calm hY hv) (π := wide E) (N := N) (h₀ := born) (e := fun _ h => thinly i₀ h)
    (e' := fun _ h => (D * (b / 2) + D * (1 / (2 * E * b) + 2) * ((look E h.2.2).1 ⬝ᵥ h.2.2.1 *ᵥ (look E h.2.2).1)) + D * (if Right E (Pi.single i₀ 1) h.2.2 then 0 else 1)) (fun n h hh => by
      obtain ⟨p1, -, -, p4, p5⟩ := held S hv (E := E) spot_strides rfl hh
      set y := (look E h.2.2).1 ⬝ᵥ h.2.2.1 *ᵥ (look E h.2.2).1 with hy
      have y0 : 0 ≤ y := Gaussian.form_nonneg p1 _
      have one : ∀ i ∈ univ.erase i₀, (Pi.single i 1 : k → ℝ) ⬝ᵥ h.2.2.1 *ᵥ Pi.single i 1 ≤ b / 2 + (1 / (2 * E * b) + 2) * y + (if Right E (Pi.single i₀ 1) h.2.2 then 0 else 1) := fun i _ => by
        have ee : (Pi.single i 1 : k → ℝ) ⬝ᵥ Pi.single i 1 = 1 := by simp
        have c0 : 0 ≤ (1 / (2 * E * b) + 2) * y := by positivity
        split_ifs with hr
        · have h1 := far_pull p1 E0 hv hr ee
          rw [← hy] at h1
          set p := (Pi.single i 1 : k → ℝ) ⬝ᵥ h.2.2.1 *ᵥ Pi.single i 1
          have e0 : 0 < √E := Real.sqrt_pos.2 E0
          have e2 := Real.sq_sqrt E0.le
          have y2 := Real.sq_sqrt y0
          have h2 : √y ≤ √E * (b / 2 + 1 / (2 * E * b) * y) := by
            have h3 : √E * (b / 2 + 1 / (2 * E * b) * y) - √y = (√E * b - √y) ^ 2 / (2 * √E * b) := by
              conv_lhs => rw [← e2, ← y2]
              rw [Real.sqrt_sq e0.le, Real.sqrt_sq (Real.sqrt_nonneg y)]
              field_simp; ring
            have : 0 ≤ (√E * b - √y) ^ 2 / (2 * √E * b) := by positivity
            linarith
          refine le_of_mul_le_mul_left (h1.trans ?_) e0
          linarith
        · have := p4 (Pi.single i 1)
          rw [← p5 rfl, ee] at this; linarith
      refine (sum_le_card_nsmul _ _ _ one).trans (le_of_eq ?_)
      rw [nsmul_eq_mul, cD]; ring) N _ .start
  have h2 := paid_for S hv (E := E) (g₀ := ()) (spot_strides (k := k)) zero_le_one rfl (mul_one N).symm
  have h3 := rare hY hv hN0 hE
  rw [toll_add, toll_add, Account.toll_const, toll_mul, toll_mul] at up
  have h4 : 1 * (5 / 4 : ℝ) ^ (1 - 1) * (9 / 8 * Y ^ 2) * nats k (Y ^ 2 / 4) (Y ^ 2) N = T := by simp [T]
  rw [h4] at h2
  have h5 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ D * (1 / (2 * E * b) + 2))
  have h6 := mul_le_mul_of_nonneg_left h3 D0.le
  have h7 : √(N * T / E) = N * b := by
    rw [show N * T / E = (N * b) ^ 2 by rw [mul_pow, b2]; field_simp]; exact Real.sqrt_sq (by positivity)
  have h8 : 1 / (2 * E * b) * T = N * b / 2 := by
    have : T = b ^ 2 * (N * E) := by rw [b2]; field_simp
    rw [this]; field_simp
  have top : toll (calm hY hv) (wide E) (fun _ h => thinly i₀ h) N born ≤ D * (√(N * T / E) + 2 * T + 1) := by
    refine (up.trans (add_le_add (add_le_add le_rfl h5) h6)).trans (le_of_eq ?_)
    rw [h7]; linear_combination D * h8
  -- from below
  set c := 2 / Y ^ 2 with hc
  have c0 : 0 < c := by positivity
  set Z := D + c * L with hZ
  have Z0 : 0 < Z := by positivity
  have low := little_known hY (E := E) (N := N) hv (θ := D / Z) N born .start
  rw [← eL] at low
  have e1 : ∑ i ∈ univ.erase i₀, (2 * (D / Z) - (D / Z) ^ 2 * ((Pi.single i 1 : k → ℝ) ⬝ᵥ (born (k := k)).2.2.1⁻¹ *ᵥ Pi.single i 1)) = D * (2 * (D / Z) - (D / Z) ^ 2) := by
    rw [← cD, ← nsmul_eq_mul, ← sum_const]; exact sum_congr rfl fun i _ => by simp
  rw [e1] at low
  have h9 := low.trans top
  have e2 : N * (D * (2 * (D / Z) - (D / Z) ^ 2)) - (D / Z) ^ 2 * N * c * L = D * (N * D / Z) := by
    have : c * L = Z - D := by rw [hZ]; ring
    rw [mul_assoc _ c L, this]; field_simp; ring
  rw [e2] at h9
  have h10 := le_of_mul_le_mul_left h9 D0
  rwa [div_le_iff₀ Z0] at h10
end Width
end Checks
end DoubtAdapts
end Bamdp

#print axioms Bamdp.DoubtAdapts.Checks.echo_keeps
#print axioms Bamdp.DoubtAdapts.Checks.pull
#print axioms Bamdp.DoubtAdapts.Checks.far_pull
#print axioms Bamdp.DoubtAdapts.Checks.width_costs
