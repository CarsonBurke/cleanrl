import BamdpOwnAnyWays
import BamdpHeldPrice
/-! # A reading of `BamdpOwnAnyWays`, with checks

The theorems are true as written, for exact normal beliefs, known moves and ways from a compact set. One can be had better (`2/3` isn't the order), and three sentences claim more than the theorems.

**Better: a root and a log** (`every_body_root`). The same bodies, with at least one hidden number. The best agent loses at most `C √N (1 + log N)`, in place of `C N^(2/3)`; each agent that goes by the own critic within the slack at most `9 exp (2 + 3 e) / s (log₂ N + 3)` times that. The rival takes the way with the most of its mean pay and `β = 2 √(1 + log N)` widths of it (`Hopeful`). An episode loses it `2 β` widths of its own way, and a little for worlds far off (`hopeful_loses`). The squares of these widths are paid by the fall of `log det` of the covariance, a log of `N` in all (`width_paid`). `C` hangs on the body, the noise and the first belief, as in `power`. The rival is only there for the bound; it isn't what to build.
* Not in Lean: a floor of the order `√N` in this class. By hand: two hidden numbers, acts `u` from a disc, pay `u · w - |u|² / 2`. In worlds from a square inside the disc the best act is `w` itself, an act's loss is `|w - u|² / 2`, and what tells of `w` across itself is only strays. That is `free_root` in `BamdpLinearFloor`, which has the pays told as `± G`; for normal noise the same step is by hand. The normal belief is at least a constant times the belief there, and no loss is below nought. So the root is right for the class, up to the log. With finitely many ways the order is `log² N` at most (`any_body`). Not new: for ways from a round compact set both sides are known (Rusmevichientong and Tsitsiklis 2010, from memory).

**The slack has an edge at one `cert`** (`by_mean_takes`, `one_cert_too_many`). There is an agent for every slack `0 < e + g`, but the bound needs `g + s ≤ 1`, `s > 0`, so `g < 1`. That is no matter of the proof: with finitely many ways, whoever lives by the mean for ever `Takes` with `e = g = 1`, and in `dare` it loses the same `least > 0` in every episode.

**A natural body is in** (`swing`, `swings`): endless places, moves that aren't linear, pushes from `[-1, 1]` with a cost, kicks to either side.

**What a runner has that `Runner` doesn't.** Kicks of a continuous law, or whose chances hang on the place or the act. Kicks that aren't seen. A start that changes; an end that comes by falling. Moves that jump, as at a foothold: `step` is continuous in place and act together. Pay that isn't linear in known keys. Noise in the pay that hangs on the place or the act: it is one known width. A belief that is sure of some number, as the covariance has to be positive.

**The rival** is as free as the agent and no freer: any measurable rule of the same record, told `N` besides. Neither can answer pays within an episode. A rival that throws coins isn't in; by hand it does no better in the mean.

**One function for the whole life?** Not from the start. `own_units` is exact but keeps the count: nothing in it makes `W (m)` at one `m` a function of `W` at another. That `√t` can be taken out is for beliefs where one episode tells little, and by hand.
Computed (job 48004, stay or go, noise 1, 255 episodes): the shape of the critic at `t = 256` used at all ages, `W_t = √(t/256) W_256` at the same mean in widths and the same `t P`. Its agent's loss over that of the best agent told `N`; in brackets the same for the exact own critic, and for who lives by the mean.

    first P / Y²    mean 0              one width below nought
    64              1.20 (1.09, 1.77)   16.0 (1.77, 17.5)
    4               1.51 (1.38, 2.49)   11.1 (1.69, 12.1)
    1               1.78 (1.36, 3.89)   5.47 (1.64, 5.91)
    1/4             1.48 (1.39, 4.20)   2.05 (1.59, 2.64)
    1/16            1.34 (1.36, 3.18)   1.44 (1.39, 1.34)

What a go takes off is told down to `0.05` of the true at `P / Y² = 64`, `0.30` at `4` and `0.52` at `1`, in records where a go is best. In the terms of `near_by_falls` that is `θ`. From `1/4` down it is between `0.47` and `2.7` of it. So the one function asks too little just where one episode tells much, which is the start of a life. It does as well as the exact critic once `P / Y² ≤ 1/16`. Till then the count, or `P / Y²`, has to go in too.
* The text's "about 5% at mean 0, once `P / Y² ≤ 1/4`" holds at `t P = 4` (`.3850` to `.3660`). At `t P = 1` the same table has `.3767` to `.3241`, 14%.

**`BamdpOneTheorem`.** `one_theorem` puts no bound on the ways, so a continuum is in as it stands. `picks_exists` there wants countably many states. The body here isn't yet written as one of its bodies.

Not here: how `C` grows with the body, unknown moves, what it costs to find a least way.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory Filter
open scoped ENNReal NNReal Topology
namespace Bamdp
namespace OwnAnyWays.Checks
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine OwnCritic OwnAnyWays AnyBody

section Root
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

/-- The most of the mean pay and `β` widths of it. -/
def Hopeful (B : Body k U O L) (M : Mind k H Y) (β : ℝ) (h : H) (u : U) : Prop :=
  ∀ b, B.pay (M.mean h) b + β * wid M h (B.keys b) ≤ B.pay (M.mean h) u + β * wid M h (B.keys u)

/-- How far off the mean the world is, in widths, all numbers together. -/
noncomputable def off (M : Mind k H Y) (h : H) (w : k → ℝ) : ℝ := Belief.energy (M.C h) (M.mean h) w

lemma off_nn (h : H) (w : k → ℝ) : 0 ≤ off M h w := form_nonneg (M.pos h).inv _

lemma off_bounds (h : H) (w x : k → ℝ) : |x ⬝ᵥ (w - M.mean h)| ≤ √(off M h w) * wid M h x := by
  set d := w - M.mean h with hd
  have hu := (isUnit_iff_isUnit_det _).1 (M.pos h).isUnit
  have e : x ⬝ᵥ d = x ⬝ᵥ M.C h *ᵥ ((M.C h)⁻¹ *ᵥ d) := by rw [(PricedEpisodes.undo (M.pos h) d).1]
  have h1 := form_sq_le (M.pos h) x ((M.C h)⁻¹ *ᵥ d)
  rw [← e, (PricedEpisodes.undo (M.pos h) d).1, dotProduct_comm ((M.C h)⁻¹ *ᵥ d)] at h1
  rw [← Real.sqrt_sq_eq_abs, wid, ← Real.sqrt_mul (off_nn h w)]
  refine Real.sqrt_le_sqrt (h1.trans_eq ?_)
  rw [mul_comm]; rfl

/-- Few worlds are far off. -/
lemma off_rare (h : H) : ∫⁻ w, M.bel h w * ENNReal.ofReal (Real.exp (off M h w / 4)) = ENNReal.ofReal (√(2 ^ Fintype.card k)) := by
  have p2 : ((2 : ℝ) • M.C h).PosDef := (M.pos h).smul (by norm_num)
  obtain ⟨h1, h2⟩ := Belief.normalVec_integral p2 (M.mean h)
  have e : ∀ w, M.bel h w * ENNReal.ofReal (Real.exp (off M h w / 4)) = ENNReal.ofReal (√(2 ^ Fintype.card k)) * ENNReal.ofReal (Belief.normalVec ((2 : ℝ) • M.C h) (M.mean h) w) := fun w => by
    rw [Mind.bel, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (Real.sqrt_nonneg _)]
    congr 1
    have e1 : Belief.energy ((2 : ℝ) • M.C h) (M.mean h) w = off M h w / 2 := by
      have : ((2 : ℝ) • M.C h)⁻¹ = (2 : ℝ)⁻¹ • (M.C h)⁻¹ := by
        have := Matrix.inv_smul (A := M.C h) (2 : ℝ) ((isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)
        rwa [invOf_eq_inv] at this
      rw [off, Belief.energy, Belief.energy, this, smul_mulVec, dotProduct_smul, smul_eq_mul]; ring
    have d0 := (M.pos h).det_pos
    rw [Belief.normalVec, Belief.normalVec, e1, det_smul, Real.sqrt_mul (by positivity : (0 : ℝ) ≤ 2 ^ Fintype.card k)]
    have e2 : Real.exp (-(off M h w / 2) / 2) = Real.exp (-off M h w / 2) * Real.exp (off M h w / 4) := by rw [← Real.exp_add]; congr 1; ring
    rw [e2]
    have s1 : √((2 : ℝ) ^ Fintype.card k) ≠ 0 := by positivity
    have s2 : √(M.C h).det ≠ 0 := by positivity
    have s3 : √(2 * Real.pi) ^ Fintype.card k ≠ 0 := by positivity
    change _ * Real.exp (-off M h w / 2) * _ = _
    have e3 : √((2 : ℝ) ^ Fintype.card k) * (√(2 * Real.pi) ^ Fintype.card k * (√((2 : ℝ) ^ Fintype.card k) * √(M.C h).det))⁻¹ = (√(2 * Real.pi) ^ Fintype.card k * √(M.C h).det)⁻¹ := by
      rw [mul_left_comm (√(2 * Real.pi) ^ Fintype.card k), mul_inv, mul_inv_cancel_left₀ s1]
    linear_combination (-(Real.exp (-off M h w / 2) * Real.exp (off M h w / 4))) * e3
  simp only [e]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one, mul_one]

lemma off_meas (h : H) : Measurable (off M h) := by
  unfold off Belief.energy
  exact meas_dot (by fun_prop) (meas_mulVec measurable_const (by fun_prop))

/-- **What a hopeful episode loses**: `2 β` widths of the way it takes, and a little for worlds far off. -/
lemma hopeful_loses (hhat : ∀ v, ∃ u, B.pay v u = top v) {β S : ℝ} (hβ : 2 ≤ β) {h : H} (hS : ∀ u, wid M h (B.keys u) ≤ S) {u : U} (hu : Hopeful B M β h u) :
    lacks B M top h u ≤ ENNReal.ofReal (2 * S * √(2 ^ Fintype.card k) * Real.exp (-(β ^ 2 / 4))) + ENNReal.ofReal (2 * β * wid M h (B.keys u)) := by
  have S0 : 0 ≤ S := (wid_nn h _).trans (hS u)
  have point : ∀ w, top w - B.pay w u ≤ 2 * S * Real.exp (-(β ^ 2 / 4)) * Real.exp (off M h w / 4) + 2 * β * wid M h (B.keys u) := fun w => by
    obtain ⟨b, hb⟩ := hhat w
    have h1 := hu b
    have h2 := (abs_le.1 (off_bounds (M := M) h w (B.keys b))).2
    have h3 := (abs_le.1 (off_bounds (M := M) h w (B.keys u))).1
    set r := √(off M h w) with hr
    have r2 : r ^ 2 = off M h w := Real.sq_sqrt (off_nn h w)
    have r0 : 0 ≤ r := Real.sqrt_nonneg _
    set x := wid M h (B.keys b)
    set y := wid M h (B.keys u)
    have x0 : 0 ≤ x := wid_nn _ _
    have y0 : 0 ≤ y := wid_nn _ _
    have h4 : top w - B.pay w u ≤ (r - β) * (x + y) + 2 * β * y := by
      rw [← hb]; simp only [Body.pay, dotProduct_sub] at *; nlinarith
    refine h4.trans (add_le_add ?_ le_rfl)
    rw [mul_assoc, ← Real.exp_add, ← r2]
    rcases le_total r β with c | c
    · exact (mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)).trans (by positivity)
    have h5 : r - β ≤ Real.exp (-(β ^ 2 / 4) + r ^ 2 / 4) := by
      have := Real.add_one_le_exp (-(β ^ 2 / 4) + r ^ 2 / 4)
      nlinarith [mul_nonneg (sub_nonneg.2 c) (by linarith : 0 ≤ r + β - 4)]
    calc _ ≤ Real.exp (-(β ^ 2 / 4) + r ^ 2 / 4) * (S + S) := mul_le_mul h5 (add_le_add (hS b) (hS u)) (by linarith) (Real.exp_pos _).le
      _ = _ := by ring
  calc _ ≤ ∫⁻ w, (ENNReal.ofReal (2 * S * Real.exp (-(β ^ 2 / 4))) * (M.bel h w * ENNReal.ofReal (Real.exp (off M h w / 4))) + M.bel h w * ENNReal.ofReal (2 * β * wid M h (B.keys u))) := lintegral_mono fun w => by
        dsimp only
        rw [mul_left_comm, ← mul_add, ← ENNReal.ofReal_mul (by positivity)]
        exact mul_le_mul_right ((ENNReal.ofReal_le_ofReal (point w)).trans ENNReal.ofReal_add_le) _
    _ = _ := by
        rw [lintegral_add_right _ ((M.bel_meas h).mul_const _), bel_const, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, off_rare, ← ENNReal.ofReal_mul (by positivity)]
        congr 2; ring

/-- **What the episodes tell in all is a log**: one step of it. -/
lemma room_goes [Nonempty k] (hY : 0 < Y) {u : U} {o : O} {b : ℝ} (hb : (B.told Y L u o).trace ≤ b) {h h' : H} (g : Goes B M u o L h h') (n : ℕ) :
    room 1 b n (M.C h') + Real.log (1 + least_told L Y * wid M h (sums B u o) ^ 2) ≤ room 1 b (n + 1) (M.C h) := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  set s := sums B u o with hs
  have pT := told_psd (B := B) (Y := Y) u o L
  have iv : ((M.C h)⁻¹)⁻¹ = M.C h := nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)
  have v0 : 0 < 1 / q := by positivity
  have pS := Belief.stepP_posDef (φ := s) v0 (M.pos h)
  have iS := Belief.stepP_inv (φ := s) v0 (M.pos h)
  have h1 : Under (M.C h') (Belief.stepP (1 / q) s (M.C h)) := by
    have e : Belief.stepP (1 / q) s (M.C h) = (Belief.stepP (1 / q) s (M.C h))⁻¹⁻¹ := (nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 pS.isUnit)).symm
    rw [goes_C hY g, e]
    refine PricedEpisodes.inv_under pS.inv ((M.pos h).inv.add_posSemidef pT) fun y => ?_
    have := told_own (B := B) hY u o y
    rw [iS, add_mulVec, dotProduct_add, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, vecMulVec_mulVec]
    simp only [dotProduct_smul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, smul_eq_mul, one_div, inv_inv]
    rw [dotProduct_comm y s, ← sq]
    exact add_le_add le_rfl this
  have h2 := HeldPrice.det_mono (M.pos h') pS h1
  have h3 := logdet_step (φ := s) v0 (M.pos h)
  rw [← wid_sq, div_div_eq_mul_div, div_one, mul_comm (wid M h s ^ 2)] at h3
  have h4 : (M.C h')⁻¹.trace ≤ (M.C h)⁻¹.trace + b := by rw [goes_told B M hY _ _ _ _ _ g, trace_add]; linarith
  have t0 := trace_inv_pos (M.pos h')
  have d0 : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have b0 : 0 ≤ b := pT.trace_nonneg.trans hb
  have h5 : Real.log (((M.C h')⁻¹.trace + n * (b / 1)) / Fintype.card k) ≤ Real.log (((M.C h)⁻¹.trace + (n + 1 : ℕ) * (b / 1)) / Fintype.card k) := by
    refine Real.log_le_log (by positivity) (div_le_div_of_nonneg_right ?_ d0.le)
    push_cast; linarith
  have h6 := mul_le_mul_of_nonneg_left h5 d0.le
  unfold room; linarith

lemma keys_in_sums (h : H) (u : U) : wid M h (B.keys u) ^ 2 ≤ ∑ o, B.p u o * wid M h (sums B u o) ^ 2 := by
  set z := B.keys u with hz
  have e : ∀ o, B.p u o * wid M h (sums B u o - z) ^ 2 = B.p u o * wid M h (sums B u o) ^ 2 - 2 * ((B.p u o • sums B u o) ⬝ᵥ M.C h *ᵥ z) + B.p u o * wid M h z ^ 2 := fun o => by
    simp only [wid_sq]
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, form_swap (M.pos h).1 z, smul_dotProduct, smul_eq_mul]; ring
  have e2 : ∑ o, (B.p u o • sums B u o) ⬝ᵥ M.C h *ᵥ z = wid M h z ^ 2 := by rw [← sum_dotProduct, wid_sq]; rfl
  have h1 : 0 ≤ ∑ o, B.p u o * wid M h (sums B u o - z) ^ 2 := sum_nonneg fun o _ => mul_nonneg (B.nn u o) (sq_nonneg _)
  simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, B.one, e2] at h1
  linarith

lemma goes_some (u : U) (o : O) (l) : ∀ h, ∃ h', Goes B M u o l h h' := by
  induction l with
  | zero => exact fun h => ⟨h, rfl⟩
  | succ l ih =>
    intro h
    obtain ⟨h', hh⟩ := ih (M.nx h (B.key l u o) 0)
    exact ⟨h', 0, hh⟩

/-- So the squared width of the way taken is paid by what is told. -/
lemma width_paid [Nonempty k] (hY : 0 < Y) {b S : ℝ} (hb : ∀ u o, (B.told Y L u o).trace ≤ b) {h : H} {u : U} (hS : ∀ o, wid M h (sums B u o) ≤ S) {a : ℝ} (ha : 0 ≤ a) (n : ℕ) :
    ENNReal.ofReal (a * wid M h (B.keys u) ^ 2) + next B M (fun h' => ENNReal.ofReal (a * ((1 + least_told L Y * S ^ 2) / least_told L Y) * room 1 b n (M.C h'))) h u ≤
      ENNReal.ofReal (a * ((1 + least_told L Y * S ^ 2) / least_told L Y) * room 1 b (n + 1) (M.C h)) := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  set c := (1 + q * S ^ 2) / q with hc
  have c0 : 0 < c := by positivity
  set R := room 1 b (n + 1) (M.C h) with hR
  set x : O → ℝ := fun o => wid M h (sums B u o) ^ 2 with hx
  have x0 : ∀ o, 0 ≤ x o := fun o => sq_nonneg _
  have small : ∀ o, x o ≤ c * Real.log (1 + q * x o) := fun o => by
    have p : 0 < 1 + q * x o := by have := x0 o; positivity
    have h1 := Real.one_sub_inv_le_log_of_pos p
    have h2 : x o ≤ S ^ 2 := pow_le_pow_left₀ (wid_nn _ _) (hS o) 2
    have h3 : 1 - (1 + q * x o)⁻¹ = q * x o / (1 + q * x o) := by field_simp; ring
    rw [h3] at h1
    refine le_trans ?_ (mul_le_mul_of_nonneg_left h1 c0.le)
    rw [hc, div_mul_div_comm, le_div_iff₀ (by positivity)]
    have := mul_le_mul_of_nonneg_left h2 (mul_nonneg (mul_nonneg q0.le q0.le) (x0 o))
    nlinarith
  have b0 : 0 ≤ b := by
    obtain ⟨o, -, -⟩ := some_course (B := B) (M := M) h u
    exact (told_psd u o L).trace_nonneg.trans (hb u o)
  have low : ∀ o, ∀ h', Goes B M u o L h h' → c * room 1 b n (M.C h') ≤ c * R - x o := fun o h' g => by
    have h1 := mul_le_mul_of_nonneg_left (room_goes hY (hb u o) g n) c0.le
    rw [mul_add] at h1; have := small o; linarith
  have pos : ∀ o, 0 ≤ c * R - x o := fun o => by
    obtain ⟨h', g⟩ := goes_some (B := B) (M := M) u o L h
    exact (mul_nonneg c0.le (room_nonneg one_pos b0 (M.pos h') n)).trans (low o h' g)
  have step : next B M (fun h' => ENNReal.ofReal (a * c * room 1 b n (M.C h'))) h u ≤ ∑ o, ENNReal.ofReal (B.p u o) * ENNReal.ofReal (a * (c * R - x o)) := by
    refine sum_le_sum fun o _ => mul_le_mul_right ?_ _
    calc _ ≤ ∫⁻ w, M.bel h w * B.tell M (fun _ _ => ENNReal.ofReal (a * (c * R - x o))) u o L w h :=
          lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' g => ENNReal.ofReal_le_ofReal (by
            rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (low o h' g) ha)) _
      _ = _ := by simp only [tell_same B M hY, bel_const]
  refine (add_le_add le_rfl step).trans ?_
  simp only [← ENNReal.ofReal_mul (B.nn u _)]
  have p0 : ∀ o ∈ (univ : Finset O), 0 ≤ B.p u o * (a * (c * R - x o)) := fun o _ => mul_nonneg (B.nn u o) (mul_nonneg ha (pos o))
  rw [← ENNReal.ofReal_sum_of_nonneg p0, ← ENNReal.ofReal_add (mul_nonneg ha (sq_nonneg _)) (sum_nonneg p0)]
  refine ENNReal.ofReal_le_ofReal ?_
  have e : ∀ o, B.p u o * (a * (c * R - x o)) = B.p u o * (a * (c * R)) - a * (B.p u o * x o) := fun o => by ring
  simp only [e, sum_sub_distrib, ← sum_mul, ← mul_sum, B.one, one_mul]
  have := mul_le_mul_of_nonneg_left (keys_in_sums (B := B) (M := M) h u) ha
  linarith

/-- **`n` episodes**, hoping `β` widths, at any price `τ > 0` of a width. -/
lemma hopeful_life [Nonempty k] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) {β : ℝ} (hβ : 2 ≤ β) (hu : ∀ h, ∃ u, Hopeful B M β h u) {b S τ : ℝ} (hb : ∀ u o, (B.told Y L u o).trace ≤ b) (hτ : 0 < τ) (n : ℕ) :
    ∀ h, (∀ u, wid M h (B.keys u) ≤ S) → (∀ u o, wid M h (sums B u o) ≤ S) →
      ahead B M top n 0 h ≤ n * ENNReal.ofReal (2 * S * √(2 ^ Fintype.card k) * Real.exp (-(β ^ 2 / 4)) + β * τ) + ENNReal.ofReal (β / τ * ((1 + least_told L Y * S ^ 2) / least_told L Y) * room 1 b n (M.C h)) := by
  induction n with
  | zero => intro h _ _; simp [ahead]
  | succ n ih =>
    intro h h1 h2
    obtain ⟨u, hu⟩ := hu h
    have S0 : 0 ≤ S := (wid_nn h _).trans (h1 u)
    set X := ENNReal.ofReal (2 * S * √(2 ^ Fintype.card k) * Real.exp (-(β ^ 2 / 4)) + β * τ) with hX
    set c := (1 + least_told L Y * S ^ 2) / least_told L Y
    have a0 : 0 ≤ β / τ := by positivity
    have l1 : lacks B M top h u ≤ X + ENNReal.ofReal (β / τ * wid M h (B.keys u) ^ 2) := by
      refine (hopeful_loses hhat hβ h1 hu).trans ?_
      rw [hX, ← ENNReal.ofReal_add (by positivity) (by have := wid_nn (M := M) h (B.keys u); positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      set y := wid M h (B.keys u)
      have : β * τ + β / τ * y ^ 2 - 2 * β * y = β * ((y - τ) ^ 2 / τ) := by field_simp; ring
      have : 0 ≤ β * ((y - τ) ^ 2 / τ) := by positivity
      linarith
    have l2 : next B M (ahead B M top n 0) h u ≤ n * X + next B M (fun h' => ENNReal.ofReal (β / τ * c * room 1 b n (M.C h'))) h u := by
      have m1 : Measurable fun _ : H => (n * X : ℝ≥0∞) := measurable_const
      rw [← next_const B M hY (n * X) h u, ← next_add B M m1]
      exact next_met fun o h' _ g => ih h' (fun v => (goes_wid hY g _).trans (h1 v)) fun v o => (goes_wid hY g _).trans (h2 v o)
    calc _ ≤ lacks B M top h u + next B M (ahead B M top n 0) h u := iInf_le _ u
      _ ≤ (X + ENNReal.ofReal (β / τ * wid M h (B.keys u) ^ 2)) + (n * X + next B M (fun h' => ENNReal.ofReal (β / τ * c * room 1 b n (M.C h'))) h u) := add_le_add l1 l2
      _ = (n + 1 : ℕ) * X + (ENNReal.ofReal (β / τ * wid M h (B.keys u) ^ 2) + next B M (fun h' => ENNReal.ofReal (β / τ * c * room 1 b n (M.C h'))) h u) := by push_cast; ring
      _ ≤ _ := add_le_add le_rfl (width_paid hY hb (h2 u) a0 n)

/-- **A root and a log**, for any ways with bounded keys: what the best agent, told how long it lives, loses at most. -/
theorem root [Nonempty k] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (hu : ∀ β h, 0 ≤ β → ∃ u, Hopeful B M β h u) {b S : ℝ} (hb : ∀ u o, (B.told Y L u o).trace ≤ b) (h : H)
    (h1 : ∀ u, wid M h (B.keys u) ≤ S) (h2 : ∀ u o, wid M h (sums B u o) ≤ S) :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ahead B M top N 0 h ≤ C * ENNReal.ofReal (√N * (1 + Real.log N)) := by
  obtain ⟨u₀, -⟩ := hhat 0
  have S0 : 0 ≤ S := (wid_nn h _).trans (h1 u₀)
  have q0 := least_told_pos (L := L) hY
  obtain ⟨o₀, -, -⟩ := some_course (B := B) (M := M) h u₀
  have b0 : 0 ≤ b := (told_psd u₀ o₀ L).trace_nonneg.trans (hb u₀ o₀)
  have d0 : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have t0 := trace_inv_pos (M.pos h)
  set T := 2 * S * √(2 ^ Fintype.card k) with hT
  have T0 : 0 ≤ T := by positivity
  set c := (1 + least_told L Y * S ^ 2) / least_told L Y with hc
  have c0 : 0 ≤ c := by positivity
  set G := |Real.log (M.C h).det + Fintype.card k * Real.log (((M.C h)⁻¹.trace + b) / Fintype.card k)| + Fintype.card k with hG
  have G0 : 0 ≤ G := by positivity
  refine ⟨(2 + T + 2 * c * G).toNNReal, fun N hN => ?_⟩
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have N0 : (0 : ℝ) < N := by linarith
  have ln0 : 0 ≤ Real.log N := Real.log_nonneg N1
  set l := 1 + Real.log N with hl
  have l1 : 1 ≤ l := by linarith
  have r1 : 1 ≤ √(N : ℝ) := Real.one_le_sqrt.2 N1
  have r2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt N0.le
  have s1 : 1 ≤ √l := Real.one_le_sqrt.2 l1
  have s2 : √l ^ 2 = l := Real.sq_sqrt (by linarith)
  have key := hopeful_life (B := B) (M := M) (top := top) hY hhat (β := 2 * √l) (by linarith) (fun h => hu _ h (by positivity)) hb (S := S) (τ := √l / √N) (by positivity) N h h1 h2
  have e1 : 2 * √l * (√l / √N) = 2 * l / √N := by rw [mul_div_assoc', mul_assoc, ← sq, s2]
  have e2 : 2 * √l / (√l / √N) = 2 * √N := by field_simp
  have e3 : Real.exp (-((2 * √l) ^ 2 / 4)) ≤ 1 / N := by
    rw [mul_pow, s2, show -((2 : ℝ) ^ 2 * l / 4) = -1 + -Real.log N by rw [hl]; ring, Real.exp_add, Real.exp_neg (Real.log N), Real.exp_log N0, one_div]
    exact mul_le_of_le_one_left (by positivity) (Real.exp_le_one_iff.2 (by norm_num))
  have e4 : room 1 b N (M.C h) ≤ G * l := by
    have h3 : Real.log (((M.C h)⁻¹.trace + N * (b / 1)) / Fintype.card k) ≤ Real.log (((M.C h)⁻¹.trace + b) / Fintype.card k) + Real.log N := by
      rw [← Real.log_mul (by positivity) N0.ne']
      refine Real.log_le_log (by positivity) ?_
      rw [div_mul_eq_mul_div]
      refine div_le_div_of_nonneg_right ?_ d0.le
      nlinarith
    have h4 := mul_le_mul_of_nonneg_left h3 d0.le
    have h5 := le_abs_self (Real.log (M.C h).det + Fintype.card k * Real.log (((M.C h)⁻¹.trace + b) / Fintype.card k))
    have h6 := abs_nonneg (Real.log (M.C h).det + Fintype.card k * Real.log (((M.C h)⁻¹.trace + b) / Fintype.card k))
    unfold room
    rw [hG, hl]; nlinarith
  rw [e1, e2, ← hc] at key
  have rm0 := room_nonneg one_pos b0 (M.pos h) N
  refine key.trans ?_
  rw [← ENNReal.ofReal_natCast N, ← ENNReal.ofReal_mul N0.le, ← ENNReal.ofReal_add (by positivity) (by positivity)]
  change _ ≤ ENNReal.ofReal (2 + T + 2 * c * G) * _
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h7 : N * (T * Real.exp (-((2 * √l) ^ 2 / 4)) + 2 * l / √N) ≤ T + 2 * l * √N := by
    have h8 : N * (T * Real.exp (-((2 * √l) ^ 2 / 4))) ≤ T := by
      calc _ ≤ N * (T * (1 / N)) := by gcongr
        _ = T := by field_simp
    have h9 : N * (2 * l / √N) = 2 * l * √N := by
      rw [mul_div_assoc', div_eq_iff (by positivity)]; nth_rewrite 1 [← r2]; ring
    rw [mul_add, h9]; linarith
  have h10 : 2 * √N * c * room 1 b N (M.C h) ≤ 2 * √N * c * (G * l) := mul_le_mul_of_nonneg_left e4 (by positivity)
  have h11 : T ≤ T * (√N * l) := le_mul_of_one_le_right T0 (one_le_mul_of_one_le_of_one_le r1 l1)
  calc _ ≤ (T * (√N * l) + 2 * l * √N) + 2 * √N * c * (G * l) := add_le_add (h7.trans (add_le_add h11 le_rfl)) h10
    _ = _ := by ring
end Root
section Compact
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable [TopologicalSpace U] {B : Body k U O L}

/-- **`every_body` with a root and a log for `N ^ (2/3)`**, the same bodies. -/
theorem every_body_root [Nonempty k] [SecondCountableTopology U] [CompactSpace U] [Nonempty U] (M : Mind k H Y) (hY : 0 < Y) (hp : ∀ o, Continuous fun u => B.p u o) (hk : ∀ l o, Continuous fun u => B.key l u o) (hf : Continuous B.fare) :
    ∃ W, Own B M (most B) W ∧ ∀ h, ∃ C : ℝ≥0,
      (∀ N : ℕ, 0 < N → ∃ σ : ℕ → H → U, (∀ n, Measurable (σ n)) ∧ ∫⁻ w, M.bel h w * B.lose M (most B) σ N w h ≤ C * ENNReal.ofReal (√N * (1 + Real.log N))) ∧
      ∀ (e g s : ℝ≥0) (act : ℕ → H → U), 0 < s → g + s ≤ 1 → (∀ m, Measurable (act m)) → Takes B M (most B) W e g act → ∀ N : ℕ, 0 < N →
        ∫⁻ w, M.bel h w * B.lose M (most B) (run act N) N w h ≤ 9 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * (C * ENNReal.ofReal (√N * (1 + Real.log N))) := by
  obtain ⟨W, hO, -, -, near⟩ := every_body M hY hp hk hf
  obtain ⟨K, hK⟩ := within hp hk hf
  have hB := smooth hK hp hk hf
  have ck : Continuous B.keys := by
    unfold Body.keys
    refine continuous_finsetSum _ fun o _ => Continuous.smul (hp o) ?_
    exact continuous_finsetSum (s := range L) (f := fun l u => B.key l u o) fun l _ => hk l o
  have cs : ∀ o, Continuous fun u => sums B u o := fun o => continuous_finsetSum (s := range L) (f := fun l u => B.key l u o) fun l _ => hk l o
  have cw : ∀ (h : H) {f : U → k → ℝ}, Continuous f → Continuous fun u => wid M h (f u) := fun h f cf => by unfold wid; fun_prop
  have bd : ∀ {f : U → ℝ}, Continuous f → ∃ c, ∀ u, f u ≤ c := fun cf => by
    obtain ⟨c, hc⟩ := (isCompact_range cf).bddAbove
    exact ⟨c, fun u => hc ⟨u, rfl⟩⟩
  have bds : ∀ {f : U → O → ℝ}, (∀ o, Continuous fun u => f u o) → ∃ c, ∀ u o, f u o ≤ c := fun cf => by
    choose c hc using fun o => bd (cf o)
    exact ⟨∑ o, |c o|, fun u o => ((hc o u).trans (le_abs_self _)).trans (single_le_sum (f := fun o => |c o|) (fun _ _ => abs_nonneg _) (mem_univ o))⟩
  have cp : ∀ v, Continuous (B.pay v) := fun v => by
    change Continuous fun u => B.keys u ⬝ᵥ v - B.fare u
    fun_prop
  have hhat : ∀ v, ∃ u, B.pay v u = most B v := fun v => by
    obtain ⟨u, -, hu⟩ := isCompact_univ.exists_isMaxOn Set.univ_nonempty (cp v).continuousOn
    exact ⟨u, le_antisymm (le_ciSup (hK.above v) u) (ciSup_le fun b => hu (Set.mem_univ b))⟩
  have hu : ∀ β h, 0 ≤ β → ∃ u, Hopeful B M β h u := fun β h _ => by
    obtain ⟨u, -, hu⟩ := isCompact_univ.exists_isMaxOn Set.univ_nonempty ((cp (M.mean h)).add ((cw h ck).const_mul β)).continuousOn
    exact ⟨u, fun b => hu (Set.mem_univ b)⟩
  obtain ⟨b, hb⟩ := bds (f := fun u o => (B.told Y L u o).trace) fun o => by
    have c : ∀ l, Continuous fun u => (Y ^ 2)⁻¹ • vecMulVec (B.key l u o) (B.key l u o) := fun l => continuous_matrix fun i j => by
      have ki : ∀ i, Continuous fun u => B.key l u o i := fun i => (continuous_apply i).comp (hk l o)
      change Continuous fun u => (Y ^ 2)⁻¹ * (B.key l u o i * B.key l u o j)
      exact ((ki i).mul (ki j)).const_mul _
    exact Continuous.matrix_trace (continuous_finsetSum (s := range L) (f := fun l u => (Y ^ 2)⁻¹ • vecMulVec (B.key l u o) (B.key l u o)) fun l _ => c l)
  refine ⟨W, hO, fun h => ?_⟩
  obtain ⟨s1, h1⟩ := bd (cw h ck)
  obtain ⟨s2, h2⟩ := bds fun o => cw h (cs o)
  obtain ⟨C, hC⟩ := root (top := most B) hY hhat hu hb h (S := max s1 s2) (fun u => (h1 u).trans (le_max_left _ _)) fun u o => (h2 u o).trans (le_max_right _ _)
  have best : ∀ N : ℕ, 0 < N → ∃ σ : ℕ → H → U, (∀ n, Measurable (σ n)) ∧ ∫⁻ w, M.bel h w * B.lose M (most B) σ N w h ≤ (2 * C : ℝ≥0) * ENNReal.ofReal (√N * (1 + Real.log N)) := fun N hN => by
    obtain ⟨act, ha, hb⟩ := best_there M hY hB hN
    refine ⟨run act N, fun n => ha _, (hb h).trans ?_⟩
    rw [ENNReal.coe_mul, mul_assoc]; exact mul_le_mul_right (hC N hN) _
  refine ⟨2 * C, best, fun e g s act s0 hs ha hf N hN => ?_⟩
  obtain ⟨σ, hσ, h6⟩ := best N hN
  obtain ⟨_, -, h7⟩ := near h
  exact ((h7 e g s act s0 hs ha hf N hN).1 σ hσ).trans (mul_le_mul_right h6 _)
end Compact

section Slack
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- **A slack of one `cert` is no agent at all**: who lives by the mean for ever is one that `Takes` with `e = g = 1`. -/
theorem by_mean_takes {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {W : ℕ → H → ℝ≥0∞} [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) {act : ℕ → H → U} (hc : ∀ m h, lacks B M top h (act m h) = cert B M top h) :
    Takes B M top W 1 1 act := fun m h => by
  obtain ⟨V, hV, mV, eV⟩ := own_is (B := B) (M := M) ht
  have e : W = V := (own_only hY ht hO).trans (own_only hY ht hV).symm
  subst e
  have mu := used_meas (B := B) (M := M) (top := top) ht
  set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ with hi
  have it : (1 + i : ℝ≥0∞) ≠ ⊤ := by rw [hi]; have : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := ENNReal.inv_ne_top.2 (by simp); finiteness
  have h1 : ∀ h, W (m + 1) h ≤ (1 + i) * W m h := fun h => by
    rw [eV]; refine iSup_le fun d => (used_later d m h).trans (mul_le_mul_right (le_iSup (fun d => used B M top d m h) d) _)
  have h2 : ∀ u, next B M (W m) h u ≤ W m h := fun u => by
    rw [eV, next_sup (fun d => mu d m) (used_mono m) h u]
    exact iSup_mono fun d => used_next hY ht d m h u
  have h3 : W m h ≤ ⨅ u, now B M top W m h u := (hO m h).trans_le (min_le_right _ _)
  rw [ENNReal.coe_one, one_mul, one_mul, now, hc]
  calc _ ≤ cert B M top h + (1 + i) * W m h := by
        refine add_le_add le_rfl ((next_mono B M h1 h _).trans ?_)
        rw [next_mul B M it]; exact mul_le_mul_right (h2 _) _
    _ ≤ _ := by rw [add_comm]; exact add_le_add (mul_le_mul_right h3 _) le_rfl

/-- And it can lose the same for ever: a whole `least` every episode, where `every_body` has another that loses `C N ^ (2/3)` at most. -/
theorem one_cert_too_many {M : Mind Unit H Y} {W : ℕ → H → ℝ≥0∞} (hY : 0 < Y) (hO : Own dare M better W) :
    ∃ act : ℕ → H → Bool, (∀ m, Measurable (act m)) ∧ Takes dare M better W 1 1 act ∧ 0 < least ∧ ∀ h, Shy M h → ∀ N, ∫⁻ w, M.bel h w * dare.lose M better (run act N) N w h = N * least := by
  set act : ℕ → H → Bool := fun _ h => decide (0 < M.mean h ()) with ha
  have ma : ∀ m, Measurable (act m) := fun m => by
    refine measurable_to_bool ?_
    have : act m ⁻¹' {true} = {h | 0 < M.mean h ()} := by ext h; simp [ha]
    rw [this]; exact measurableSet_lt measurable_const ((measurable_pi_apply ()).comp M.mmean)
  have hc : ∀ m h, lacks dare M better h (act m h) = cert dare M better h := fun m h => by
    rw [lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h]
    have : better (M.mean h) - dare.pay (M.mean h) (act m h) = 0 := by
      rw [dare_pay, better]
      by_cases c : 0 < M.mean h ()
      · simp [ha, c, c.le]
      · simp [ha, c, not_lt.1 c]
    rw [this]; simp
  refine ⟨act, ma, by_mean_takes hY better_meas hO hc, least_pos, fun h s N => ?_⟩
  have claim : ∀ n m h, Shy M h → lost dare M better act n m h = n * least := fun n => by
    induction n with
    | zero => intro m h _; simp [lost]
    | succ n ih =>
      intro m h s
      have f : act m h = false := by simp [ha, s.2]
      have := next_stay (M := M) hY (f := lost dare M better act n (m + 1)) (h := h) (c := n * least) fun h' g => ih _ _ ⟨g.1 ▸ s.1, g.2 ▸ s.2⟩
      rw [lost, f, this, shy_lacks s]; push_cast; ring
  rw [lost_is hY better_meas ma N N le_rfl, Nat.sub_self, claim N 0 h s]
end Slack

section Walks
/-- A swing with a bounded push: place and speed, a push from `[-1, 1]`, a kick to either side. What a unit of height and of speed pays isn't known; the push costs. -/
noncomputable def swing : Runner (Fin 2) (Set.Icc (-1 : ℝ) 1) Bool (ℝ × ℝ) where
  start := (0, 0)
  step x a e := (x.1 + x.2, x.2 + a - Real.sin x.1 + if e then 1 / 4 else -1 / 4)
  φ x _ := ![1 - Real.cos x.1, x.2]
  cost _ a := (a : ℝ) ^ 2
  q _ := 1 / 2
  nn _ := by norm_num
  one := by simp
  cstep _ := by fun_prop
  cφ := by
    refine continuous_pi fun i => ?_
    fin_cases i
    · change Continuous fun p : (ℝ × ℝ) × Set.Icc (-1 : ℝ) 1 => 1 - Real.cos p.1.1; fun_prop
    · change Continuous fun p : (ℝ × ℝ) × Set.Icc (-1 : ℝ) 1 => p.1.2; fun_prop
  ccost := by fun_prop

/-- **So a plain one is in**, with endless places, pushes from a continuum and moves that aren't linear. -/
theorem swings {H : Type*} [MeasurableSpace H] {Y : ℝ} (M : Mind (Fin 2) H Y) (hY : 0 < Y) (L : ℕ) (e g : ℝ≥0) (hg : 0 < e + g) :
    ∃ W act, Own (swing.body L) M (most (swing.body L)) W ∧ (∀ m, Measurable (act m)) ∧ Takes (swing.body L) M (most (swing.body L)) W e g act := by
  have : Nonempty (Set.Icc (-1 : ℝ) 1) := ⟨⟨0, by norm_num, by norm_num⟩⟩
  obtain ⟨W, hO, -, ex, -⟩ := runs (R := swing) (L := L) M hY
  obtain ⟨act, ha, ht⟩ := ex e g hg
  exact ⟨W, act, hO, ha, ht⟩
end Walks
end OwnAnyWays.Checks
end Bamdp

#print axioms Bamdp.OwnAnyWays.Checks.hopeful_loses
#print axioms Bamdp.OwnAnyWays.Checks.width_paid
#print axioms Bamdp.OwnAnyWays.Checks.root
#print axioms Bamdp.OwnAnyWays.Checks.every_body_root
#print axioms Bamdp.OwnAnyWays.Checks.by_mean_takes
#print axioms Bamdp.OwnAnyWays.Checks.one_cert_too_many
#print axioms Bamdp.OwnAnyWays.Checks.swings
