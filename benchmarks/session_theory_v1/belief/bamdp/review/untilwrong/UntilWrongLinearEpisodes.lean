import BamdpLinearEpisodes
import UntilWrongByDone

/-!
# A reading of `BamdpLinearEpisodes`

**The log.** `root_always`: in any body of the class `Asks` whose best pay bends only along what some ways tell of, the agent loses at most `(κ + 2) (3 s₀ + 4 a √N)`, `a` of the body alone. `near_root`: every linear-quadratic body is so, and one and the same agent has this and the bound of `near_any`. So where any agent must lose the root of the life the log goes, for every number of blocks; the factor then hangs on the body.

**Blocks.** `blocks_dear`: with one key and one act, and a start wide enough, ANY agent that sets `b` episodes at once loses `b / 2` times what one that sets each does, in the first block. So the `6 b` of `near_any` is right up to 12, for agents of blocks. The same sum read as one episode of `b` acts: an agent that sets an episode in advance isn't within any number free of the episode's length of one that answers the pay within it, though the moves are sure.

**Not empty.** `any_start`: the filter is a record, and any belief can be the start.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace LinearEpisodes
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone
namespace Checks
local notation "sure" => PricedEpisodes.doubt

/-! ### Never more than the root of the life, in the whole class -/

section Root
variable {k ι H U O J : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] [Fintype J] {L : ℕ} {Y κ c β : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {o₀ : O} {η : H → ℝ} {act : ℕ → H → U}

lemma add_parts {t : ℝ} {n : ℕ} {e : ℕ → ℝ} {Z : ℕ → Matrix k k ℝ} (m : k → ℝ) (hv : ∀ i < n, ∀ u₀, ∃ v, top m - B.pay m v ≤ top m - B.pay m u₀ + t * e i ∧ Under (B.told Y L u₀ o₀ + t • Z i) (B.told Y L v o₀)) (u₀ : U) :
    ∀ j ≤ n, ∃ v, top m - B.pay m v ≤ top m - B.pay m u₀ + t * ∑ i ∈ range j, e i ∧ Under (B.told Y L u₀ o₀ + t • ∑ i ∈ range j, Z i) (B.told Y L v o₀)
  | 0, _ => ⟨u₀, by simp, fun y => by simp⟩
  | j + 1, hj => by
    obtain ⟨v, h1, h2⟩ := add_parts m hv u₀ j (by omega)
    obtain ⟨v', h3, h4⟩ := hv j (by omega) v
    refine ⟨v', by rw [sum_range_succ, mul_add]; linarith, fun y => ?_⟩
    have a := h2 y; have b := h4 y
    rw [sum_range_succ]
    simp only [add_mulVec, dotProduct_add, smul_add] at a b ⊢; linarith

/-- At any mean one can do beside the best what `u j` does beside the best for `w j`, all of them, `t` times over. -/
lemma add_many (A : Asks B Y top Δ o₀ c β) (w : J → k → ℝ) (u : J → U) {t : ℝ} (ht : 0 < t) (m : k → ℝ) (s : Finset J) :
    ∃ v, top m - B.pay m v ≤ t * ∑ j ∈ s, c * (top (w j) - B.pay (w j) (u j)) ∧ Under (t • ∑ j ∈ s, Δ (w j) (u j) o₀) (B.told Y L v o₀) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    obtain ⟨u, hu⟩ := A.best m
    exact ⟨u, by simp [hu], fun y => by simpa using psd_form (told_psd (Y := Y) B L u o₀) y⟩
  | insert j s hj ih =>
    obtain ⟨v, h1, h2⟩ := ih
    obtain ⟨n, e, Z, hi, he, hZ⟩ := A.parts (w j) (u j)
    obtain ⟨v', h3, h4⟩ := add_parts (t := t) (e := e) (Z := Z) m (fun i hin u₀ => (hi i hin).2.2.2 m u₀ t ht) v n le_rfl
    refine ⟨v', ?_, fun y => ?_⟩
    · rw [sum_insert hj, mul_add]; have := mul_le_mul_of_nonneg_left he ht.le; linarith
    · have a := h2 y; have b := h4 y; have d := mul_le_mul_of_nonneg_left (hZ y) ht.le
      rw [sum_insert hj]
      simp only [add_mulVec, dotProduct_add, smul_add, smul_mulVec, dotProduct_smul, smul_eq_mul] at a b d ⊢; linarith

/-- **In every body of the class whose best pay bends only along what some ways tell of, the agent loses no more than the root of the life**: `a` is of the body alone, not of the belief, the mean or `N`. No log. -/
theorem root_always (R : Bends B top g κ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (w : J → k → ℝ) (u : J → U) {r : ℝ} (hr : ∀ l y, (g l ⬝ᵥ y) ^ 2 ≤ r * (y ⬝ᵥ (∑ j, Δ (w j) (u j) o₀) *ᵥ y)) (r0 : 0 ≤ r) :
    ∃ a, 0 ≤ a ∧ ∀ (M : Mind k H Y) (η : H → ℝ) (act : ℕ → H → U), Close M g β η → (∀ n, Measurable (act n)) → Nearly B M top g o₀ η act → ∀ N, 0 < N → ∀ h,
      ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal ((κ + 2) * (3 * sure g (M.C h)⁻¹ + 4 * a * √N)) := by
  set E := ∑ j, c * (top (w j) - B.pay (w j) (u j)) with hE
  have E0 : 0 ≤ E := sum_nonneg fun j _ => mul_nonneg A.hc (sub_nonneg.2 (R.up _ _))
  refine ⟨E + Fintype.card ι * r / 2, by positivity, fun M η act hη ha hn N hN h => ByDone.Checks.direct R A hY hη ha hn (by positivity) (fun m h => ?_) hN h⟩
  set t := √((m : ℝ) + 1) with ht
  have t0 : 0 < t := Real.sqrt_pos.2 (by positivity)
  have tt : t ^ 2 = m + 1 := Real.sq_sqrt (by positivity)
  obtain ⟨v, h1, h2⟩ := add_many A w u t0 (M.mean h) univ
  refine ⟨v, ?_⟩
  set K := then_known B M o₀ h v with hK
  have K0 : K.PosDef := known_pos h v
  have h3 : ∀ l, g l ⬝ᵥ K⁻¹ *ᵥ g l ≤ r / t := fun l => by
    set x := K⁻¹ *ᵥ g l with hx
    have e := inv_form_eq K0 (g l)
    rw [← hx] at e
    replace e : g l ⬝ᵥ x = x ⬝ᵥ K *ᵥ x := by linarith
    have a1 := h2 x
    have a2 := form_nonneg (M.pos h).inv x
    have a3 : t * (x ⬝ᵥ (∑ j, Δ (w j) (u j) o₀) *ᵥ x) ≤ g l ⬝ᵥ x := by
      rw [e, hK, then_known, add_mulVec, dotProduct_add]; rw [smul_mulVec, dotProduct_smul, smul_eq_mul] at a1; linarith
    have a4 := hr l x
    have a5 : 0 ≤ g l ⬝ᵥ x := by rw [e]; exact form_nonneg K0 x
    rw [le_div_iff₀ t0]
    rcases eq_or_lt_of_le a5 with h | h
    · rw [← h, zero_mul]; exact r0
    · have a6 : (g l ⬝ᵥ x) * ((g l ⬝ᵥ x) * t) ≤ (g l ⬝ᵥ x) * r := by nlinarith [mul_le_mul_of_nonneg_left a3 r0, mul_le_mul_of_nonneg_right a4 t0.le]
      exact le_of_mul_le_mul_left a6 h
  have h4 : sure g K ≤ Fintype.card ι * r / 2 / t := by
    have := sum_le_card_nsmul univ _ _ fun l _ => h3 l
    rw [card_univ, nsmul_eq_mul] at this
    rw [PricedEpisodes.doubt]; calc _ ≤ 1 / 2 * (Fintype.card ι * (r / t)) := by linarith
      _ = _ := by ring
  rw [count_done, ← tt]
  have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg t)
  have h6 : t ^ 2 * (Fintype.card ι * r / 2 / t) = Fintype.card ι * r / 2 * t := by field_simp
  rw [h6] at h5; linarith
end Root

/-! ### Every linear-quadratic body -/

section Linear
variable {k α H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [MeasurableSpace H] {L b : ℕ} {Y : ℝ} {E : Linear k α Unit}

lemma bend_form (q : α) (y : k → ℝ) : (E.bend L q ⬝ᵥ y) ^ 2 ≤ (∑ p, E.root q p ^ 2) * ((L : ℝ) * ∑ p, ∑ l ∈ range L, ((E.Z l () *ᵥ Pi.single p 1) ⬝ᵥ y) ^ 2) := by
  have p1 : E.p () = 1 := by simpa using E.one
  have e1 : ∀ p, ((E.slope L)ᵀ *ᵥ y) p = ∑ l ∈ range L, (E.Z l () *ᵥ Pi.single p 1) ⬝ᵥ y := fun p => by
    simp only [Linear.slope, univ_unique, sum_singleton, PUnit.default_eq_unit, p1, one_smul, mulVec_single_one]
    simp only [mulVec, dotProduct, transpose_apply, Matrix.sum_apply, col_apply, Finset.sum_mul]
    rw [sum_comm]
  have e2 : E.bend L q ⬝ᵥ y = ∑ p, E.root q p * ((E.slope L)ᵀ *ᵥ y) p := by
    change ((E.root * (E.slope L)ᵀ) *ᵥ y) q = _
    rw [← mulVec_mulVec]; rfl
  rw [e2]
  refine (sum_mul_sq_le_sq_mul_sq _ _ _).trans (mul_le_mul_of_nonneg_left ?_ (sum_nonneg fun _ _ => sq_nonneg _))
  rw [mul_sum]
  refine sum_le_sum fun p _ => ?_
  rw [e1]
  have := sum_mul_sq_le_sq_mul_sq (range L) (fun _ => 1) (fun l => (E.Z l () *ᵥ Pi.single p 1) ⬝ᵥ y)
  simpa using this

/-- **`Linear.near_any`, and by the same agent no more than the root of the life**: `a` hangs on the body, `Y` and `b` alone. So the log is no part of the rate where any agent must lose the root of the life. -/
theorem near_root (E : Linear k α Unit) (L : ℕ) (M : Mind k H Y) (hY : 0 < Y) (hb : Enough k α b) {l : α} (hl : E.bend L l ≠ 0) :
    ∃ a, 0 ≤ a ∧ ∃ act : ℕ → H → ℕ → α → ℝ, (∀ m, Measurable (act m)) ∧ ∀ R, 0 < R → ∀ h,
      ∫⁻ w, M.bel h w * (block (E.body L) b).lose M (fun w => b * E.peak L w) (run act R) R w h ≤ ENNReal.ofReal (9 * b * sure (E.bend L) (M.C h)⁻¹ + 12 * a * √R) ∧
      ∀ σ' : ℕ → H → α → ℝ, (∀ n, Measurable (σ' n)) →
        ∫⁻ w, M.bel h w * (block (E.body L) b).lose M (fun w => b * E.peak L w) (run act R) R w h ≤ ENNReal.ofReal (351 + 324 * Real.log R + 6 * b) * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ' (R * b) w h := by
  have b0 : 0 < b := by rcases hb with h | h <;> omega
  have b1 : (0 : ℝ) < b := by exact_mod_cast b0
  have RB : Bends (E.body L) (E.peak L) (E.bend L) 1 := Linear.bends
  have RBB := block_bends (b := b) RB
  have D : Beside (E.body L) Y (fun w => (E.body L).told Y L (E.best L w) ()) (E.beside Y L) := Linear.beside_sure () fun _ => rfl
  have A : Asks (block (E.body L) b) Y (fun w => b * E.peak L w) (besides (E.beside Y L) b) () 1 (E.most Y L) := Linear.blocks_ask hb
  obtain ⟨η, act, h1, h2, h3⟩ := there_is (o₀ := ()) M RBB Linear.most_nn (β := E.most Y L) (l := l) (smul_ne_zero (Real.sqrt_pos.2 b1).ne' hl) (TopologicalSpace.denseSeq (ℕ → α → ℝ)) fun m h u ε hε => by
    obtain ⟨i, hi⟩ := (TopologicalSpace.denseRange_denseSeq (ℕ → α → ℝ)).exists_mem_open ((isOpen_Iio (a := count_done (block (E.body L) b) M (fun w => b * E.peak L w) (fun l => √(b : ℝ) • E.bend L l) () m h u + ε)).preimage (Linear.blocks_near (E := E) (L := L) (b := b) M m h)) ⟨u, by simpa using hε⟩
    exact ⟨i, le_of_lt hi⟩
  set G := ∑ q, ∑ p, E.root q p ^ 2 with hG
  obtain ⟨a, a0, ha⟩ := root_always (H := H) RBB A hY (J := α) (fun _ => 0) (fun p i => E.best L 0 + if i = 0 then Pi.single p 1 else 0) (r := b * (G * (L * Y ^ 2))) (fun q y => by
    have h4 : ∀ p, ∑ l ∈ range L, ((E.Z l () *ᵥ Pi.single p 1) ⬝ᵥ y) ^ 2 ≤ Y ^ 2 * (y ⬝ᵥ besides (E.beside Y L) b 0 (fun i => E.best L 0 + if i = 0 then Pi.single p 1 else 0) () *ᵥ y) := fun p => by
      rw [besides, sum_mulVec, dotProduct_sum]
      have h5 := single_le_sum (f := fun i => y ⬝ᵥ E.beside Y L 0 (E.best L 0 + if i = 0 then Pi.single p 1 else 0) () *ᵥ y) (fun i _ => psd_form (D.psd _ _ _) y) (mem_range.2 b0)
      refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h5 (sq_nonneg Y))
      simp only [Linear.beside_alone, ite_true, add_sub_cancel_left, Linear.alone, form_sum]; field_simp
    have h6 := bend_form (E := E) (L := L) q y
    have h7 : (√(b : ℝ) • E.bend L q) ⬝ᵥ y = √b * (E.bend L q ⬝ᵥ y) := by rw [smul_dotProduct, smul_eq_mul]
    rw [h7, mul_pow, Real.sq_sqrt b1.le, sum_mulVec, dotProduct_sum]
    have h8 := sum_le_sum fun p (_ : p ∈ univ) => h4 p
    rw [← mul_sum] at h8
    have h9 : ∑ p, E.root q p ^ 2 ≤ G := single_le_sum (f := fun q => ∑ p, E.root q p ^ 2) (fun q _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ q)
    have n1 : 0 ≤ ∑ p, ∑ l ∈ range L, ((E.Z l () *ᵥ Pi.single p 1) ⬝ᵥ y) ^ 2 := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
    have G0 : 0 ≤ G := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
    calc _ ≤ (b : ℝ) * (G * (L * ∑ p, ∑ l ∈ range L, ((E.Z l () *ᵥ Pi.single p 1) ⬝ᵥ y) ^ 2)) := mul_le_mul_of_nonneg_left (h6.trans (mul_le_mul_of_nonneg_right h9 (by positivity))) b1.le
      _ ≤ (b : ℝ) * (G * (L * (Y ^ 2 * _))) := by gcongr
      _ = _ := by ring) (by positivity)
  refine ⟨a, a0, act, h2, fun R hR h => ⟨?_, fun σ' hσ' => ?_⟩⟩
  · refine (ha M η act h1 h2 h3 R hR h).trans (le_of_eq ?_)
    rw [wider b1.le]; congr 1; ring
  · have l0 := Real.log_natCast_nonneg R
    refine (free_rivals RB D (fun w => told_psd _ _ _ _) hY b0 hR (by positivity) zero_le_two (fun n => h2 _) hσ' (done_paid RBB A hY h1 h3 R h) (done_gives RBB A hY h1 h2 h3 R h)).trans (le_of_eq ?_)
    congr 2; ring
end Linear

/-! ### Blocks are paid for, and so is not answering within the episode -/

section Dear
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {b : ℕ} {M : Mind Unit H Y}

local notation "one" => oneAct Unit 1 one_pos

lemma one_loss (hY : 0 < Y) (h : H) (a : Unit → ℝ) : ∫⁻ w, M.bel h w * ENNReal.ofReal ((one).peak 1 w - ((one).body 1).pay w a) = ENNReal.ofReal (1 / 2 * ((M.mean h () - a ()) ^ 2 + M.C h () ())) := by
  have e : ∀ w, (one).peak 1 w - ((one).body 1).pay w a = 1 / 2 * (((fun _ => 1 : Unit → ℝ) ⬝ᵥ w - a ()) ^ 2) := fun w => by
    rw [Linear.loses_square]
    have : (one).best 1 w = w := by simp [Linear.best, Linear.slope, oneAct]
    rw [this]; simp [oneAct, dotProduct]; ring
  have sq := M.square hY h (fun _ => 1) (a ())
  simp only [e, ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2), mul_left_comm _ (ENNReal.ofReal (1 / 2))]
  have mq : Measurable fun w : Unit → ℝ => M.bel h w * ENNReal.ofReal (((fun _ => 1 : Unit → ℝ) ⬝ᵥ w - a ()) ^ 2) := (M.bel_meas h).mul (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
  refine (lintegral_const_mul _ mq).trans ?_
  rw [sq]; congr 2; simp [dotProduct, mulVec]

lemma step_any {k α : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] {M : Mind k H Y} (E : Linear k α Unit) {L : ℕ} (hY : 0 < Y) {σ : ℕ → H → α → ℝ} (hσ : ∀ n, Measurable (σ n)) (n : ℕ) (h : H) {c : ℝ≥0∞}
    (later : ∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + (E.body L).told Y L (σ n h) () → ∫⁻ w, M.bel h' w * (E.body L).lose M (E.peak L) σ n w h' ≤ c) :
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ (n + 1) w h ≤ (∫⁻ w, M.bel h w * ENNReal.ofReal (E.peak L w - (E.body L).pay w (σ n h))) + c := by
  have RB : Bends (E.body L) (E.peak L) (E.bend L) 1 := Linear.bends
  have ml := (E.body L).lose_meas M RB.mtop hσ n
  have h1 := (E.body L).onward (M := M) hY ml (σ n h) () L h later
  have mt : Measurable fun w => M.bel h w * (E.body L).tell M ((E.body L).lose M (E.peak L) σ n) (σ n h) () L w h := (M.bel_meas h).mul (((E.body L).tell_at M ml (σ n h) () L).comp (measurable_id.prodMk measurable_const))
  have p1 : (E.body L).p (σ n h) () = 1 := sure_p _
  have e : ∀ w, M.bel h w * (E.body L).lose M (E.peak L) σ (n + 1) w h = M.bel h w * ENNReal.ofReal (E.peak L w - (E.body L).pay w (σ n h)) + M.bel h w * (E.body L).tell M ((E.body L).lose M (E.peak L) σ n) (σ n h) () L w h := fun w => by
    rw [← mul_add, Body.lose, univ_unique, sum_singleton, PUnit.default_eq_unit, p1, ENNReal.ofReal_one, one_mul]
  simp only [e]
  rw [lintegral_add_right _ mt]
  exact add_le_add le_rfl h1

lemma step_loses (hY : 0 < Y) {σ : ℕ → H → Unit → ℝ} (hσ : ∀ n, Measurable (σ n)) (n : ℕ) (h : H) {c : ℝ≥0∞}
    (later : ∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + ((one).body 1).told Y 1 (σ n h) () → ∫⁻ w, M.bel h' w * ((one).body 1).lose M ((one).peak 1) σ n w h' ≤ c) :
    ∫⁻ w, M.bel h w * ((one).body 1).lose M ((one).peak 1) σ (n + 1) w h ≤ ENNReal.ofReal (1 / 2 * ((M.mean h () - σ n h ()) ^ 2 + M.C h () ())) + c := by
  rw [← one_loss hY]; exact step_any (one) hY hσ n h later

lemma one_inv (h : H) : M.C h () () * (M.C h)⁻¹ () () = 1 := by
  have := congrFun (congrFun (Matrix.mul_nonsing_inv (M.C h) ((M.pos h).det_pos.ne'.isUnit)) ()) ()
  simpa [Matrix.mul_apply] using this

lemma one_told (u : Unit → ℝ) : ((one).body 1).told Y 1 u () () () = (Y ^ 2)⁻¹ * (u ()) ^ 2 := by
  simp [Body.told, Linear.body, oneAct, vecMulVec_apply, sq]

lemma by_mean_cheap (hY : 0 < Y) {σ : ℕ → H → Unit → ℝ} (hσ : ∀ n, Measurable (σ n)) : ∀ n, (∀ m < n, σ m = M.mean) → ∀ h, 1 ≤ (M.C h)⁻¹ () () → ∫⁻ w, M.bel h w * ((one).body 1).lose M ((one).peak 1) σ n w h ≤ ENNReal.ofReal (n / 2)
  | 0, _, h, _ => by simp [Body.lose]
  | n + 1, hm, h, hC => by
    refine (step_loses hY hσ n h (c := ENNReal.ofReal (n / 2)) fun h' hh => by_mean_cheap hY hσ n (fun m hmn => hm m (by omega)) h' ?_).trans ?_
    · rw [hh, Matrix.add_apply, one_told]; have : 0 ≤ (Y ^ 2)⁻¹ * (σ n h ()) ^ 2 := by positivity
      linarith
    · have c0 : 0 < M.C h () () := (M.pos h).diag_pos
      have c1 : M.C h () () ≤ 1 := by nlinarith [one_inv (M := M) h]
      rw [hm n (by omega), ← ENNReal.ofReal_add (by rw [sub_self]; positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [sub_self]; push_cast; linarith

/-- **Blocks are paid for in full**: one key, one act, a start as wide as `Y² + b`. ANY agent that sets `b` episodes at once loses at least `b / 2` times what one that sets each of them does, over the first block. So the `6 b` is right but for a factor. Read `b` acts of one episode for `b` episodes: that is as true of an agent that sets its episode in advance, against one that answers the pay within it. -/
theorem blocks_dear (hY : 0 < Y) (hb : 0 < b) {h : H} (hm : M.mean h = 0) (hC : Y ^ 2 + b ≤ M.C h () ()) :
    ∃ σ' : ℕ → H → Unit → ℝ, (∀ n, Measurable (σ' n)) ∧ (∫⁻ w, M.bel h w * ((one).body 1).lose M ((one).peak 1) σ' b w h ≠ ⊤) ∧ ∀ σ : ℕ → H → ℕ → Unit → ℝ, (∀ n, Measurable (σ n)) →
      ENNReal.ofReal (b / 2) * ∫⁻ w, M.bel h w * ((one).body 1).lose M ((one).peak 1) σ' b w h ≤ ∫⁻ w, M.bel h w * (block ((one).body 1) b).lose M (fun w => b * (one).peak 1 w) σ 1 w h := by
  obtain ⟨n, rfl⟩ : ∃ n, b = n + 1 := ⟨b - 1, by omega⟩
  have RB : Bends ((one).body 1) ((one).peak 1) ((one).bend 1) 1 := Linear.bends
  set σ' : ℕ → H → Unit → ℝ := fun m => if m = n then fun _ _ => Y else M.mean with hσ
  have ms : ∀ m, Measurable (σ' m) := fun m => by simp only [hσ]; split_ifs; exacts [measurable_const, M.mmean]
  have c0 : 0 < M.C h () () := (M.pos h).diag_pos
  have key : ∫⁻ w, M.bel h w * ((one).body 1).lose M ((one).peak 1) σ' (n + 1) w h ≤ ENNReal.ofReal (M.C h () ()) := by
    refine (step_loses hY ms n h (c := ENNReal.ofReal (n / 2)) fun h' hh => by_mean_cheap hY ms n (fun m hmn => by simp [hσ, hmn.ne]) h' ?_).trans ?_
    · have i0 : 0 < (M.C h)⁻¹ () () := (M.pos h).inv.diag_pos
      rw [hh, Matrix.add_apply, one_told]; simp only [hσ, ite_true]
      rw [inv_mul_cancel₀ (by positivity)]; linarith
    · rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      simp only [hσ, ite_true, hm]; push_cast at hC ⊢; simp only [Pi.zero_apply]; nlinarith
  refine ⟨σ', ms, ne_top_of_le_ne_top ENNReal.ofReal_ne_top key, fun σ hσ' => ?_⟩
  refine le_trans ?_ (ByDone.Checks.first_doubt (block_bends RB) hY hσ' one_pos h)
  refine (mul_le_mul_right key _).trans (le_of_eq ?_)
  rw [wider (by positivity), doubt_trace, Linear.bend_is, ← ENNReal.ofReal_mul (by positivity)]
  congr 1
  simp [Linear.slope, oneAct, Matrix.trace]; ring
end Dear

/-! ### There is such a record -/

/-- The filter itself is a record: so `Mind` isn't empty, and any belief can be the start. -/
theorem any_start {k : Type*} [Fintype k] [DecidableEq k] {Y : ℝ} (hY : 0 < Y) (C₀ : Matrix k k ℝ) (hC : C₀.PosDef) (m₀ : k → ℝ) :
    ∃ (M : Mind k ({C : Matrix k k ℝ // C.PosDef} × (k → ℝ)) Y) (h : _), M.C h = C₀ ∧ M.mean h = m₀ := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have ms : Measurable fun p : ({C : Matrix k k ℝ // C.PosDef} × (k → ℝ)) × (k → ℝ) × ℝ => Belief.spread (Y ^ 2) p.1.1.1 p.2.1 :=
    (meas_dot measurable_snd.fst (meas_mulVec (measurable_subtypeVal.comp measurable_fst.fst) measurable_snd.fst)).const_add _
  have mg : Measurable fun p : ({C : Matrix k k ℝ // C.PosDef} × (k → ℝ)) × (k → ℝ) × ℝ => Belief.gain (Y ^ 2) p.1.1.1 p.2.1 :=
    ms.inv.smul (meas_mulVec (measurable_subtypeVal.comp measurable_fst.fst) measurable_snd.fst)
  refine ⟨{ C := fun h => h.1.1
            mean := fun h => h.2
            nx := fun h z y => (⟨Belief.stepP (Y ^ 2) z h.1.1, Belief.stepP_posDef hY2 h.1.2⟩, h.2 + (y - z ⬝ᵥ h.2) • Belief.gain (Y ^ 2) h.1.1 z)
            pos := fun h => h.1.2
            mC := measurable_subtypeVal.comp measurable_fst
            mmean := measurable_snd
            mnx := ?_
            C_nx := fun _ _ _ => rfl
            mean_nx := fun _ _ _ => rfl }, (⟨C₀, hC⟩, m₀), rfl, rfl⟩
  refine (Measurable.subtype_mk ?_).prodMk (measurable_fst.snd.add ((measurable_snd.snd.sub (meas_dot measurable_snd.fst measurable_fst.snd)).smul mg))
  have mP : Measurable fun p : ({C : Matrix k k ℝ // C.PosDef} × (k → ℝ)) × (k → ℝ) × ℝ => p.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst
  exact meas_kda (fun i => meas_gain _ mP measurable_snd.fst i) measurable_snd.fst measurable_const mP

end Checks
end LinearEpisodes
end Bamdp

#print axioms Bamdp.LinearEpisodes.Checks.root_always
#print axioms Bamdp.LinearEpisodes.Checks.near_root
#print axioms Bamdp.LinearEpisodes.Checks.blocks_dear
#print axioms Bamdp.LinearEpisodes.Checks.any_start
