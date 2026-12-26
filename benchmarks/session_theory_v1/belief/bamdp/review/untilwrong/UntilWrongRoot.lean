import BamdpOwnAnyWays
import BamdpHeldPrice
/-! `root_log`: in any body with bounded keys whose best pay is attained, the best agent loses at most `C √(N (1 + log N))`. Better by `√log` than `every_body_root` in `UntilWrongOwnAnyWays`, and for ways from any set; `C` hangs on the body and the belief. Written by the reader of `BamdpAnyBody`; not yet read independently. -/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnAnyWays
namespace UntilWrongOwnAnyWays
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine OwnCritic
open AnyBody (wid wid_sq wid_nn wid_meas sums least_told least_told_pos told_own told_psd goes_C goes_wid next_met)

section Root
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

lemma keys_sums (u : U) (x : k → ℝ) : B.keys u ⬝ᵥ x = ∑ o, B.p u o * (sums B u o ⬝ᵥ x) := by
  rw [Body.keys, sum_dotProduct]; exact Finset.sum_congr rfl fun o _ => by rw [smul_dotProduct, smul_eq_mul]; rfl

/-- What isn't known of a way's pay is no more than what isn't known of its courses', in the mean. -/
lemma wid_courses (u : U) (h : H) : wid M h (B.keys u) ^ 2 ≤ ∑ o, B.p u o * wid M h (sums B u o) ^ 2 := by
  set x := B.keys u with hx
  have h1 : ∀ o, 2 * (sums B u o ⬝ᵥ M.C h *ᵥ x) - x ⬝ᵥ M.C h *ᵥ x ≤ wid M h (sums B u o) ^ 2 := fun o => by
    have := form_nonneg (M.pos h) (sums B u o - x)
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, symm_form (M.pos h) (sums B u o) x] at this
    rw [wid_sq]; linarith
  have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (B.nn u o)
  refine le_trans (le_of_eq ?_) h2
  simp only [mul_sub]
  rw [sum_sub_distrib, ← sum_mul, B.one, one_mul, show ∑ o, B.p u o * (2 * (sums B u o ⬝ᵥ M.C h *ᵥ x)) = 2 * ∑ o, B.p u o * (sums B u o ⬝ᵥ M.C h *ᵥ x) by rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring, ← keys_sums, wid_sq, ← hx]
  ring

/-- **One episode**: there is a way that loses now no more than `b` times what isn't known of its own pay (squared), and `1 / (4 b)` for each hidden number. It is the way with the most of its mean pay and `b` times that square. -/
lemma bold (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (hle : ∀ v u, B.pay v u ≤ top v) (h : H) {b ε G : ℝ} (hb : 0 < b) (hε : 0 < ε) (hG : ∀ u, wid M h (B.keys u) ^ 2 ≤ G) :
    ∃ u, lacks B M top h u ≤ ENNReal.ofReal (b * wid M h (B.keys u) ^ 2 + (Fintype.card k / (4 * b) + ε)) := by
  set μ := M.mean h with hμ
  have pC := M.pos h
  set v : U → ℝ := fun u => B.pay μ u + b * wid M h (B.keys u) ^ 2 with hv
  have bd : BddAbove (Set.range v) := ⟨top μ + b * G, by rintro _ ⟨u, rfl⟩; exact add_le_add (hle _ _) (mul_le_mul_of_nonneg_left (hG u) hb.le)⟩
  obtain ⟨u₀, -⟩ := hhat μ
  have : Nonempty U := ⟨u₀⟩
  obtain ⟨u, hu⟩ := exists_lt_of_lt_ciSup (show (⨆ u, v u) - ε < ⨆ u, v u by linarith)
  set S := ⨆ u, v u with hS
  obtain ⟨R, hR⟩ := HeldPrice.root pC.inv.posSemidef
  have en : ∀ z : k → ℝ, ∑ l, (R l ⬝ᵥ z) ^ 2 = z ⬝ᵥ (M.C h)⁻¹ *ᵥ z := fun z => by
    rw [hR, HeldPrice.form_root, dotProduct]; exact sum_congr rfl fun l _ => by rw [sq]; rfl
  have tr : ∑ l, R l ⬝ᵥ M.C h *ᵥ R l = Fintype.card k := by
    have e : ∀ l, R l ⬝ᵥ M.C h *ᵥ R l = (R * M.C h * Rᵀ) l l := fun l => by
      rw [Matrix.mul_assoc, mul_apply_eq_vecMul, dotProduct_mulVec, ← dotProduct_mulVec]
      simp only [Matrix.mul_apply, dotProduct, mulVec, vecMul, transpose_apply]
    calc _ = (R * M.C h * Rᵀ).trace := sum_congr rfl fun l _ => e l
      _ = _ := by rw [trace_mul_comm, ← Matrix.mul_assoc, ← hR, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 pC.isUnit), trace_one]
  have a0 : 0 ≤ S - B.pay μ u := by
    have h1 := le_ciSup bd u
    have h2 : B.pay μ u ≤ v u := le_add_of_nonneg_right (by positivity)
    linarith
  have h3 := M.squares hY h (f := fun w => top w - B.pay w u) (-B.keys u) R (a := S - B.pay μ u) (r := 1 / (4 * b)) a0 (by positivity) (fun w => sub_nonneg.2 (hle _ _)) fun w => by
    obtain ⟨u', hu'⟩ := hhat w
    set z := w - μ with hz
    have ew : w = μ + z := by rw [hz]; abel
    have h4 : B.pay w u' = B.pay μ u' + B.keys u' ⬝ᵥ z := by rw [Body.pay, Body.pay, ew, dotProduct_add]; ring
    have h5 : B.pay w u = B.pay μ u + B.keys u ⬝ᵥ z := by rw [Body.pay, Body.pay, ew, dotProduct_add]; ring
    have h6 := le_ciSup bd u'
    have h7 := inv_form_ge pC z ((2 * b) • B.keys u')
    rw [mulVec_smul, dotProduct_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, smul_eq_mul, dotProduct_comm z, ← wid_sq] at h7
    have h8 : B.keys u' ⬝ᵥ z ≤ b * wid M h (B.keys u') ^ 2 + 1 / (4 * b) * (z ⬝ᵥ (M.C h)⁻¹ *ᵥ z) := by
      have : 1 / (4 * b) * (2 * (2 * b * (B.keys u' ⬝ᵥ z)) - 2 * b * (2 * b * wid M h (B.keys u') ^ 2)) ≤ 1 / (4 * b) * (z ⬝ᵥ (M.C h)⁻¹ *ᵥ z) := mul_le_mul_of_nonneg_left h7 (by positivity)
      have e : 1 / (4 * b) * (2 * (2 * b * (B.keys u' ⬝ᵥ z)) - 2 * b * (2 * b * wid M h (B.keys u') ^ 2)) = B.keys u' ⬝ᵥ z - b * wid M h (B.keys u') ^ 2 := by field_simp; ring
      linarith
    rw [en, neg_dotProduct, ← hu', h4, h5]
    simp only [hv] at h6
    linarith
  refine ⟨u, h3.trans (ENNReal.ofReal_le_ofReal ?_)⟩
  rw [tr]
  simp only [hv] at hu
  have : 1 / (4 * b) * (Fintype.card k : ℝ) = Fintype.card k / (4 * b) := by ring
  linarith

/-- **What an episode tells of its own course's pay comes off the determinant.** -/
lemma room_drops [Nonempty k] (hY : 0 < Y) {u : U} {o : O} {h h' : H} (g : Goes B M u o L h h') {T : ℝ} (hT : (B.told Y L u o).trace ≤ T) (n : ℕ) :
    room 1 T n (M.C h') + Real.log (1 + least_told L Y * wid M h (sums B u o) ^ 2) ≤ room 1 T (n + 1) (M.C h) := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  set s := sums B u o with hs
  have pC := M.pos h
  have pC' := M.pos h'
  have vi : 0 < q⁻¹ := by positivity
  have pS := Belief.stepP_posDef (φ := s) vi pC
  have iS := Belief.stepP_inv (φ := s) vi pC
  have iC : (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y L u o := goes_told B M hY _ _ _ _ _ g
  have u1 : Under (Belief.stepP q⁻¹ s (M.C h))⁻¹ (M.C h')⁻¹ := fun y => by
    rw [iS, iC, add_mulVec, dotProduct_add, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, vecMulVec_mulVec, inv_inv, smul_eq_mul]
    have h1 := told_own (B := B) hY u o y
    have e : y ⬝ᵥ MulOpposite.op (s ⬝ᵥ y) • s = (s ⬝ᵥ y) ^ 2 := by rw [dotProduct_smul, dotProduct_comm y s]; simp [sq]
    rw [e]; linarith
  have u2 : Under (M.C h') (Belief.stepP q⁻¹ s (M.C h)) := by
    have := inv_under pS.inv pC'.inv u1
    rwa [nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 pS.isUnit), nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 pC'.isUnit)] at this
  have d1 := HeldPrice.det_mono pC' pS u2
  have d2 := logdet_step (φ := s) vi pC
  rw [div_inv_eq_mul, mul_comm _ q, ← wid_sq] at d2
  have t1 : (M.C h')⁻¹.trace + n * (T / 1) ≤ (M.C h)⁻¹.trace + (n + 1 : ℕ) * (T / 1) := by rw [iC, trace_add]; push_cast; linarith
  have t0 := trace_inv_pos pC'
  have T0 : 0 ≤ T := le_trans (told_psd (B := B) (Y := Y) u o L).trace_nonneg hT
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have l1 : Real.log (((M.C h')⁻¹.trace + n * (T / 1)) / Fintype.card k) ≤ Real.log (((M.C h)⁻¹.trace + (n + 1 : ℕ) * (T / 1)) / Fintype.card k) :=
    Real.log_le_log (by positivity) (by gcongr)
  have := mul_le_mul_of_nonneg_left l1 hd.le
  rw [room, room]; linarith

/-- **The best agent**, by that rule of every episode. -/
lemma climbs [Nonempty k] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (hle : ∀ v u, B.pay v u ≤ top v) {b ε G T : ℝ} (hb : 0 < b) (hε : 0 < ε) (G0 : 0 ≤ G) (T0 : 0 ≤ T) (hT : ∀ u o, (B.told Y L u o).trace ≤ T) (n : ℕ) :
    ∀ h, (∀ u o, least_told L Y * wid M h (sums B u o) ^ 2 ≤ G) → ahead B M top n 0 h ≤ ENNReal.ofReal (b * (1 + G) / least_told L Y * room 1 T n (M.C h) + n * (Fintype.card k / (4 * b) + ε)) := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  set e := (Fintype.card k : ℝ) / (4 * b) + ε with he
  have e0 : 0 ≤ e := by positivity
  set κ := b * (1 + G) / q with hκ
  have κ0 : 0 ≤ κ := by positivity
  induction n with
  | zero => intro h _; rw [ahead, zero_mul]; exact zero_le
  | succ n ih =>
    intro h hG
    have wG : ∀ u, wid M h (B.keys u) ^ 2 ≤ G / q := fun u => by
      refine (wid_courses u h).trans ?_
      calc _ ≤ ∑ o, B.p u o * (G / q) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by rw [le_div_iff₀ q0, mul_comm]; exact hG u o) (B.nn u o)
        _ = _ := by rw [← sum_mul, B.one, one_mul]
    obtain ⟨u, hu⟩ := bold hY hhat hle h hb hε wG
    set A := κ * room 1 T (n + 1) (M.C h) + n * e with hA
    -- what each course leaves
    have left : ∀ o h', Goes B M u o L h h' → κ * room 1 T n (M.C h') + n * e ≤ A - b * wid M h (sums B u o) ^ 2 := fun o h' g => by
      have h1 := room_drops hY g (hT u o) n
      set x := q * wid M h (sums B u o) ^ 2 with hx
      have x0 : 0 ≤ x := by positivity
      have h2 : x / (1 + G) ≤ Real.log (1 + x) := by
        have h3 := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + x by linarith)
        refine le_trans ?_ h3
        have : 1 - (1 + x)⁻¹ = x / (1 + x) := by field_simp; ring
        rw [this]
        exact div_le_div_of_nonneg_left x0 (by linarith) (by linarith [hG u o])
      have h4 : κ * (x / (1 + G)) = b * wid M h (sums B u o) ^ 2 := by rw [hκ, hx]; field_simp
      have h5 := mul_le_mul_of_nonneg_left (show room 1 T n (M.C h') + x / (1 + G) ≤ room 1 T (n + 1) (M.C h) by linarith) κ0
      rw [mul_add, h4] at h5
      rw [hA]; linarith
    have low : ∀ o, 0 ≤ A - b * wid M h (sums B u o) ^ 2 := fun o => by
      obtain ⟨h', g⟩ := goes_some B M u o L h
      refine le_trans ?_ (left o h' g)
      have := room_nonneg one_pos T0 (M.pos h') n
      positivity
    have h1 : next B M (ahead B M top n 0) h u ≤ ENNReal.ofReal (A - b * wid M h (B.keys u) ^ 2) := by
      calc _ ≤ ∑ o, ENNReal.ofReal (B.p u o) * ENNReal.ofReal (A - b * wid M h (sums B u o) ^ 2) := by
            refine sum_le_sum fun o _ => mul_le_mul_right ?_ _
            calc _ ≤ ∫⁻ w, M.bel h w * B.tell M (fun _ _ => ENNReal.ofReal (A - b * wid M h (sums B u o) ^ 2)) u o L w h := by
                  refine lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' g => ?_) _
                  refine (ih h' fun u' o' => ?_).trans (ENNReal.ofReal_le_ofReal (left o h' g))
                  exact (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (wid_nn _ _) (goes_wid hY g _) 2) q0.le).trans (hG u' o')
              _ = _ := by simp only [tell_world hY]; exact bel_const M h _
        _ = ENNReal.ofReal (∑ o, B.p u o * (A - b * wid M h (sums B u o) ^ 2)) := by
            rw [ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn u o) (low o)]
            exact sum_congr rfl fun o _ => (ENNReal.ofReal_mul (B.nn u o)).symm
        _ ≤ _ := by
            refine ENNReal.ofReal_le_ofReal ?_
            simp only [mul_sub]
            rw [sum_sub_distrib, ← sum_mul, B.one, one_mul]
            have h2 := mul_le_mul_of_nonneg_left (wid_courses (B := B) (M := M) u h) hb.le
            rw [mul_sum] at h2
            have h3 : ∑ o, B.p u o * (b * wid M h (sums B u o) ^ 2) = ∑ o, b * (B.p u o * wid M h (sums B u o) ^ 2) := sum_congr rfl fun _ _ => by ring
            linarith
    have a0 : 0 ≤ A - b * wid M h (B.keys u) ^ 2 := by
      have h2 := sum_nonneg fun o (_ : o ∈ univ) => mul_nonneg (B.nn u o) (low o)
      by_contra hn
      push Not at hn
      -- some course is as wide as the way
      have h3 : ∑ o, B.p u o * (A - b * wid M h (sums B u o) ^ 2) ≤ A - b * wid M h (B.keys u) ^ 2 := by
        simp only [mul_sub]
        rw [sum_sub_distrib, ← sum_mul, B.one, one_mul]
        have h2 := mul_le_mul_of_nonneg_left (wid_courses (B := B) (M := M) u h) hb.le
        rw [mul_sum] at h2
        have h3 : ∑ o, B.p u o * (b * wid M h (sums B u o) ^ 2) = ∑ o, b * (B.p u o * wid M h (sums B u o) ^ 2) := sum_congr rfl fun _ _ => by ring
        linarith
      linarith
    refine (iInf_le _ u).trans ((add_le_add hu h1).trans ?_)
    rw [← ENNReal.ofReal_add (by positivity) a0]
    refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
    rw [hA]; push_cast; ring

/-- **The best agent loses at most a number times `√(N (1 + log N))`**, in any body with bounded keys. -/
theorem root_log [Nonempty k] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (hle : ∀ v u, B.pay v u ≤ top v) {K : ℝ} (hK : ∀ l u o i, |B.key l u o i| ≤ K) (h : H) :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ahead B M top N 0 h ≤ C * ENNReal.ofReal √(N * (1 + Real.log N)) := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  set d : ℝ := (Fintype.card k : ℝ) with hd'
  have hd : (0 : ℝ) < d := Nat.cast_pos.2 Fintype.card_pos
  obtain ⟨u₀, -⟩ := hhat 0
  obtain ⟨o₀, -⟩ : ∃ o, 0 < B.p u₀ o := by
    by_contra hn; push Not at hn
    have := B.one u₀; have := sum_nonpos fun o (_ : o ∈ univ) => hn o; linarith
  -- what one episode tells
  set T := L * ((Y ^ 2)⁻¹ * (d * K ^ 2)) with hT'
  have T0 : 0 ≤ T := by positivity
  have hT : ∀ u o, (B.told Y L u o).trace ≤ T := fun u o => by
    rw [Body.told, trace_sum]
    calc _ ≤ ∑ _ ∈ range L, (Y ^ 2)⁻¹ * (d * K ^ 2) := sum_le_sum fun l _ => by
          rw [trace_smul, trace_vecMulVec, smul_eq_mul]
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          calc _ ≤ ∑ _ : k, K ^ 2 := sum_le_sum fun i _ => by rw [← sq, ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hK l u o i) 2
            _ = _ := by simp [hd']
      _ = _ := by simp [hT']
  -- how wide any course is believed
  set W := ∑ i, ∑ j, (L * K) * (|M.C h i j| * (L * K)) with hW
  have sK : ∀ u o i, |sums B u o i| ≤ L * K := fun u o i => by
    rw [sums, Finset.sum_apply]
    calc _ ≤ ∑ l ∈ range L, |B.key l u o i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _ ∈ range L, K := sum_le_sum fun l _ => hK l u o i
      _ = _ := by simp
  have K0 : 0 ≤ L * K := by
    obtain ⟨i⟩ := (inferInstance : Nonempty k)
    exact (abs_nonneg _).trans (sK u₀ o₀ i)
  have wW : ∀ u o, wid M h (sums B u o) ^ 2 ≤ W := fun u o => by
    rw [wid_sq, dotProduct]
    simp only [mulVec, dotProduct, mul_sum]
    refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
    refine (le_abs_self _).trans ?_
    rw [abs_mul, abs_mul]
    exact mul_le_mul (sK u o i) (mul_le_mul_of_nonneg_left (sK u o j) (abs_nonneg _)) (by positivity) K0
  have W0 : 0 ≤ W := (sq_nonneg _).trans (wW u₀ o₀)
  set P := (M.C h)⁻¹.trace with hP
  have P0 : 0 < P := trace_inv_pos (M.pos h)
  set D := |Real.log (M.C h).det| + d * |Real.log ((P + T) / d)| + d with hD
  have D0 : 0 ≤ D := by positivity
  refine ⟨((1 + q * W) / q * D + d / 2).toNNReal, fun N hN => ?_⟩
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have N0 : (0 : ℝ) < N := by linarith
  have l0 := Real.log_nonneg N1
  set ℓ := 1 + Real.log N with hℓ
  have ℓ1 : 1 ≤ ℓ := by linarith
  set b := √(N / ℓ) with hb
  have b0 : 0 < b := Real.sqrt_pos.2 (by positivity)
  set r := √(N * ℓ) with hr
  have r0 : 0 < r := Real.sqrt_pos.2 (by positivity)
  have e1 : b * ℓ = r := by
    rw [hb, hr, show (N : ℝ) * ℓ = N / ℓ * ℓ ^ 2 by field_simp, Real.sqrt_mul (by positivity), Real.sqrt_sq (by linarith)]
  have e2 : N / b = r := by
    rw [div_eq_iff b0.ne', hr, hb, ← Real.sqrt_mul (by positivity), show (N : ℝ) * ℓ * (N / ℓ) = N ^ 2 by field_simp, Real.sqrt_sq N0.le]
  have rm : room 1 T N (M.C h) ≤ D * ℓ := by
    have h1 : Real.log ((P + N * (T / 1)) / d) ≤ Real.log N + Real.log ((P + T) / d) := by
      rw [← Real.log_mul N0.ne' (by positivity)]
      refine Real.log_le_log (by positivity) ?_
      rw [div_one, ← mul_div_assoc]; gcongr; nlinarith
    have h2 := mul_le_mul_of_nonneg_left h1 hd.le
    have h3 := le_abs_self (Real.log (M.C h).det)
    have h4 := mul_le_mul_of_nonneg_left (le_abs_self (Real.log ((P + T) / d))) hd.le
    have h5 : 0 ≤ (|Real.log (M.C h).det| + d * |Real.log ((P + T) / d)|) * Real.log N := by positivity
    rw [room]
    calc _ ≤ |Real.log (M.C h).det| + d * |Real.log ((P + T) / d)| + d * Real.log N := by linarith
      _ ≤ _ := by rw [hD, hℓ]; nlinarith
  refine (climbs hY hhat hle b0 (show 0 < d / (4 * b) by positivity) (by positivity : 0 ≤ q * W) T0 hT N h fun u o => mul_le_mul_of_nonneg_left (wW u o) q0.le).trans ?_
  have C0 : 0 ≤ (1 + q * W) / q * D + d / 2 := by positivity
  rw [show (((((1 + q * W) / q * D + d / 2).toNNReal : ℝ≥0)) : ℝ≥0∞) = ENNReal.ofReal ((1 + q * W) / q * D + d / 2) from rfl, ← ENNReal.ofReal_mul C0]
  refine ENNReal.ofReal_le_ofReal ?_
  calc _ ≤ b * (1 + q * W) / q * (D * ℓ) + N * (d / (4 * b) + d / (4 * b)) := by gcongr
    _ = (1 + q * W) / q * D * (b * ℓ) + d / 2 * (N / b) := by field_simp; ring
    _ = _ := by rw [e1, e2]; ring
end Root
end UntilWrongOwnAnyWays
end OwnAnyWays
end Bamdp
