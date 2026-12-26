import BamdpByDone
import UntilWrongLeastPlan

/-!
# A reading of `BamdpByDone`

**The bound isn't empty.** `first_doubt`: any agent loses what isn't known at the start, `s₀ > 0`. `by_counting`: the agent's loss is finite, and by counting episodes alone at most `(κ + 2) N` times that of any other. So a bound by `log N` says something only where it is below `3 N`.

**The log.**
* `direct`: if right after `m` episodes some way has `count_done` no more than `a √(m + 1)`, at every record, the agent loses at most `(κ + 2) (3 s₀ + 4 a √N)`, for every `N`. No price, no `Asks` beyond its best way, no log.
* `chain_direct`, `chain_free`: a chain is so. One agent, not told `N`, is within `9 + 3456 d² / |J|` of any agent, for every `N` at which the start knows little along the two axes or more in `J`. The first doubt is counted `9` times and not `log² N`.

**The class.**
* `steered_asks`: any body with keys linear in what is done, more acts than directions and a square cost, whose keys can be steered one by one, is in `Asks`. So the chain isn't alone.
* `one_act_out`: one act an episode and two directions: not in it, whatever is taken for `Δ`, `c`, `β`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace ByDone
open Gaussian PricedEpisodes KeepLiving LeastPlan
namespace Checks
local notation "sure" => PricedEpisodes.doubt

section General
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c β : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {o₀ : O} {η : H → ℝ} {act σ' : ℕ → H → U}

/-! ### Neither side is empty -/

/-- Any agent loses the first doubt at least. So nothing is ever compared with nought. -/
theorem first_doubt (R : Bends B top g κ) (hY : 0 < Y) (hσ' : ∀ n, Measurable (σ' n)) (hN : 0 < N) (h : H) : ENNReal.ofReal (sure g (M.C h)⁻¹) ≤ ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  refine le_trans ?_ ((le_add_of_nonneg_left zero_le).trans (LeastPlan.Checks.lose_ge R hY hσ' h))
  calc _ = ∫⁻ w, M.bel h w * ENNReal.ofReal (sure g (M.C h)⁻¹) := by rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
    _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (by simp only [count]; exact le_self_add) _

/-- **What the agent is within of any other by counting alone**: `(κ + 2) N`. `by_done` says something only where its own number is less. And the agent's loss is finite. -/
theorem by_counting (R : Bends B top g κ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act) (hσ' : ∀ n, Measurable (σ' n)) (hN : 0 < N) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≠ ⊤ ∧ ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal ((κ + 2) * N) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have h1 := done_loses R A hY hη ha hn N h
  refine ⟨ne_top_of_le_ne_top (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (unknown_ne M hY N h)) h1, ?_⟩
  rw [ENNReal.ofReal_mul (by linarith [R.hκ]), ENNReal.ofReal_natCast, mul_assoc]
  exact h1.trans (mul_le_mul_right ((unknown_fin M hY N h).trans (mul_le_mul_right (first_doubt R hY hσ' hN h) _)) _)

/-! ### A direct count, with no log -/

lemma falling {T : ℕ → ℝ} {a : ℝ} (ha : 0 ≤ a) (hT : ∀ i, 0 ≤ T i) (n : ℕ) (h : ∀ i < n, (i + 1) * T (i + 1) ≤ a * √(i + 1) + T i) : ∑ i ∈ range (n + 1), T i + T n ≤ 3 * T 0 + 4 * a * √n := by
  induction n with
  | zero => simp; linarith [hT 0]
  | succ n ih =>
    have h1 := ih fun i hi => h i (by omega)
    have h2 := h n (by omega)
    have n0 : (0 : ℝ) < n + 1 := by positivity
    set r := √((n : ℝ) + 1) with hr
    have r0 : 0 < r := Real.sqrt_pos.2 n0
    have r2 : r * r = n + 1 := Real.mul_self_sqrt n0.le
    have q0 := Real.sqrt_nonneg (n : ℝ)
    have q2 : √(n : ℝ) * √(n : ℝ) = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
    rw [sum_range_succ, Nat.cast_succ, ← hr]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp only [Nat.cast_zero, zero_add, Real.sqrt_one, one_mul] at h2 hr ⊢
      rw [hr] at h2 ⊢; simp; linarith [hT 0]
    have n1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    -- `2 T' ≤ T + 2 a / r`, and `1 / r ≤ 2 (r - √n)`
    have h3 : 1 ≤ 2 * r * (r - √n) := by nlinarith [sq_nonneg (r - √n)]
    have h4 : (n + 1) * (2 * T (n + 1)) ≤ (n + 1) * (T n + 4 * a * (r - √n)) := by
      have e1 : 2 * (a * r) ≤ (n + 1) * (4 * a * (r - √n)) := by
        have := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 2 * a * r)
        rw [← r2]; linarith
      have e2 : 2 * T n ≤ (n + 1) * T n := mul_le_mul_of_nonneg_right (by linarith) (hT n)
      rw [mul_add]; linarith
    have h5 := le_of_mul_le_mul_left h4 n0
    linarith

/-- **No log where one way can always ask for enough.** If after `m` episodes, at every record, some way has a count of `a √(m + 1)` at most, the agent loses `(κ + 2)(3 s + 4 a √N)` at most, `s` the first doubt, for every `N`. -/
theorem direct (R : Bends B top g κ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act) {a : ℝ} (a0 : 0 ≤ a)
    (asks : ∀ m h, ∃ u, count_done B M top g o₀ m h u ≤ a * √(m + 1)) (hN : 0 < N) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal ((κ + 2) * (3 * sure g (M.C h)⁻¹ + 4 * a * √N)) := by
  refine (done_loses R A hY hη ha hn N h).trans ?_
  rw [ENNReal.ofReal_mul (by linarith [R.hκ])]
  refine mul_le_mul_right ?_ _
  have key : ∀ w, count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) N w h ≤ ENNReal.ofReal (3 * sure g (M.C h)⁻¹ + 4 * a * √N) := fun w => by
    have h1 := count_lives B M (σ := run act N) (f := fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (g := fun _ _ _ => 0) hY w (ENNReal.ofReal (3 * sure g (M.C h)⁻¹ + 4 * a * √N)) N 0 0 h fun r hr => by
      rw [zero_add, add_zero, sum_const_zero, add_zero, ← ENNReal.ofReal_sum_of_nonneg fun m _ => sure_nn (r m)]
      refine ENNReal.ofReal_le_ofReal ?_
      obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
      set T : ℕ → ℝ := fun i => sure g (M.C (r (n - i)))⁻¹ with hT
      have T0 : T 0 = sure g (M.C h)⁻¹ := by simp only [hT, Nat.sub_zero]; rw [hr.1]
      have h2 := falling (T := T) a0 (fun i => sure_nn _) n fun i hi => by
        have e := life_next hY A.one (n + 1) h r hr (n - (i + 1)) (by omega)
        have e2 : n - (i + 1) + 1 = n - i := by omega
        have e3 : run act (n + 1) (n - i) = act i := by simp only [run]; congr 1; omega
        rw [e2, e3] at e
        obtain ⟨u, hu⟩ := asks i (r (n - i))
        have h3 := (hn i (r (n - i)) u).trans (add_le_add hu (hη.doubt _))
        rw [count_done] at h3
        have h4 := sub_nonneg.2 (R.up (M.mean (r (n - i))) (act i (r (n - i))))
        simp only [hT]; rw [e]; linarith
      have e : ∑ m ∈ range (n + 1), sure g (M.C (r m))⁻¹ = ∑ i ∈ range (n + 1), T i := by
        rw [← sum_range_reflect]; exact Finset.sum_congr rfl fun i _ => by simp only [hT]; congr 4
      rw [e, ← T0]
      have h5 : √(n : ℝ) ≤ √((n + 1 : ℕ) : ℝ) := Real.sqrt_le_sqrt (by push_cast; linarith)
      have h6 := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ 4 * a)
      have h7 : 0 ≤ T n := sure_nn _
      linarith
    rw [count_none B M hY N (fun _ _ _ _ => rfl)] at h1
    simpa using h1
  refine (lintegral_mono fun w => mul_le_mul_right (key w) _).trans (le_of_eq ?_)
  rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
end General

/-! ### The chain, with no log and no `S` -/

section Chain
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ : ℝ} {S : ℕ}

lemma doubt_least {K : Matrix k k ℝ} (hK : K.PosDef) (hρ : 0 < ρ) {q : ℝ} (hq : 0 < q) (h : ∀ y : k → ℝ, q * (y ⬝ᵥ y) ≤ y ⬝ᵥ K *ᵥ y) : sure (rays S ρ) K ≤ reach S ρ * Fintype.card k / (2 * q) := by
  have t0 := reach_nonneg (S := S) hρ
  have h1 : ∀ l, rays S ρ l ⬝ᵥ K⁻¹ *ᵥ rays S ρ l ≤ reach S ρ / q := fun l => by
    set x := K⁻¹ *ᵥ rays S ρ l with hx
    have e := inv_form_eq hK (rays S ρ l)
    have h2 := h x
    have h3 : 0 ≤ (rays S ρ l - q • x) ⬝ᵥ (rays S ρ l - q • x) := self_nonneg' _
    have h4 : rays S ρ l ⬝ᵥ rays S ρ l = reach S ρ := by rw [rays, single_dotProduct, Pi.single_eq_same, Real.mul_self_sqrt t0]
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm x (rays S ρ l), h4] at h3
    rw [← hx] at e
    rw [le_div_iff₀ hq]; nlinarith
  rw [PricedEpisodes.doubt]
  have h2 := sum_le_card_nsmul univ _ _ fun l _ => h1 l
  rw [card_univ, nsmul_eq_mul] at h2
  calc _ ≤ 1 / 2 * (Fintype.card k * (reach S ρ / q)) := by linarith
    _ = _ := by field_simp

/-- In a chain a slow sway of `b` moves asks for enough, at any record. -/
lemma chain_can (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS0 : 0 < S) {b : ℕ} (hb : 0 < b) (hS : 4 * (b * Fintype.card k) ≤ S) (m : ℕ) (h : H) :
    ∃ u, count_done (chain S ρ) M (crown S ρ) (rays S ρ) () m h u ≤ Fintype.card k * Y * √(20 * (reach S ρ * ρ)) / b * √(m + 1) := by
  have t0 := reach_pos hρ hS0
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  set r := √(20 * (reach S ρ * ρ)) * √((m : ℝ) + 1) with hr
  have r0 : 0 < r := by positivity
  have r2 : r ^ 2 = 20 * (reach S ρ * ρ) * (m + 1) := by rw [hr, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
  set q := b * r / (20 * ρ * Y) with hq
  have q0 : 0 < q := by positivity
  set E := √(20 * Y ^ 2 * q / b ^ 3) with hE'
  have hE : E ^ 2 = 20 * Y ^ 2 * q / b ^ 3 := Real.sq_sqrt (by positivity)
  refine ⟨go ρ (M.mean h) + E • LeastPlan.Checks.sway S b, ?_⟩
  have h1 : sure (rays S ρ) (then_known (chain S ρ) M () h (go ρ (M.mean h) + E • LeastPlan.Checks.sway S b)) ≤ reach S ρ * Fintype.card k / (2 * q) := doubt_least (known_pos h _) hρ q0 fun y => by
    rw [then_known, add_mulVec, dotProduct_add, Body.told, form_sum]
    have h2 := mul_le_mul_of_nonneg_left (LeastPlan.Checks.sway_tells (ρ := ρ) hb hS E (M.mean h) y) (by positivity : 0 ≤ (Y ^ 2)⁻¹)
    rw [hE] at h2
    have h3 := form_nonneg (M.pos h).inv y
    have h4 : (Y ^ 2)⁻¹ * (20 * Y ^ 2 * q / b ^ 3 * b ^ 3 / 20 * (y ⬝ᵥ y)) = q * (y ⬝ᵥ y) := by field_simp
    rw [h4] at h2
    simp only [chain] at h2 ⊢; linarith
  rw [count_done, chain_loss hρ]
  simp only [Pi.add_apply, add_sub_cancel_left, Pi.smul_apply, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_sum, LeastPlan.Checks.sway_sum hS]
  have h5 := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ m + 1)
  refine (add_le_add le_rfl h5).trans (le_of_eq ?_)
  have e1 : ρ / 2 * (E * (E * (Fintype.card k * b))) = Fintype.card k * Y * r / b / 2 := by
    rw [show E * (E * ((Fintype.card k : ℝ) * b)) = E ^ 2 * (Fintype.card k * b) by ring, hE, hq]; field_simp
  have e2 : ((m : ℝ) + 1) * (reach S ρ * Fintype.card k / (2 * q)) = Fintype.card k * Y * r / b / 2 := by
    have : ((m : ℝ) + 1) * reach S ρ * (20 * ρ) = r ^ 2 := by rw [r2]; ring
    rw [hq]; field_simp; linear_combination (Fintype.card k : ℝ) * this
  rw [e1, e2, hr]; ring

/-- **`chain_rate` with no log, for every `N`, and with small numbers**: `9` times the first doubt, and `√N`. -/
theorem chain_direct [Nonempty k] (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) {b : ℕ} (hb : 0 < b) (hS : 4 * (b * Fintype.card k) ≤ S) :
    ∃ act : ℕ → H → Fin S → k → ℝ, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ h : H,
      ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (run act N) N w h ≤ ENNReal.ofReal (9 * sure (rays S ρ) (M.C h)⁻¹ + 54 * Fintype.card k * Y * √(N * reach S ρ * ρ) / b) := by
  have d0 : 0 < Fintype.card k := Fintype.card_pos
  have hS1 : Fintype.card k < S := by have := Nat.le_mul_of_pos_left (Fintype.card k) hb; omega
  have hS0 : 0 < S := by omega
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  have t0 := reach_nonneg (S := S) hρ
  obtain ⟨η, act, hη, ha, hn⟩ := chain_has (S := S) M hY hρ hS1
  refine ⟨act, ha, fun N hN h => ?_⟩
  refine (direct (chain_bends hρ) (chain_asks hY hρ hS1) hY hη ha hn (by positivity) (chain_can M hY hρ hS0 hb hS) hN h).trans (ENNReal.ofReal_le_ofReal ?_)
  have e : √(20 * (reach S ρ * ρ)) * √N = √20 * √(N * reach S ρ * ρ) := by rw [← Real.sqrt_mul (by positivity), ← Real.sqrt_mul (by norm_num)]; congr 1; ring
  have h20 : √(20 : ℝ) ≤ 4.479 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have q0 := Real.sqrt_nonneg (N * reach S ρ * ρ)
  set q := √(N * reach S ρ * ρ)
  have e2 : (1 + 2) * (3 * sure (rays S ρ) (M.C h)⁻¹ + 4 * (Fintype.card k * Y * √(20 * (reach S ρ * ρ)) / b) * √N) = 9 * sure (rays S ρ) (M.C h)⁻¹ + 12 * √20 * (Fintype.card k * Y * q / b) := by
    linear_combination (12 * (Fintype.card k : ℝ) * Y / b) * e
  rw [e2]
  have h1 := mul_le_mul_of_nonneg_right (by linarith : 12 * √20 ≤ 54) (by positivity : 0 ≤ Fintype.card k * Y * q / b)
  calc _ ≤ 9 * sure (rays S ρ) (M.C h)⁻¹ + 54 * (Fintype.card k * Y * q / b) := by linarith
    _ = _ := by ring

/-- **In a chain the one agent that isn't told `N` is within a constant of any agent, with no log and no `S`**: `9 + 3456 d² / |J|`, for every `N` at which the start knows less than half of `enough` along two axes or more. -/
theorem chain_free [Nonempty k] (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : 4 * Fintype.card k ≤ S) :
    ∃ act : ℕ → H → Fin S → k → ℝ, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ (h : H) (J : Finset k), 2 ≤ J.card → (∀ y : k → ℝ, (∀ i ∉ J, y i = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ enough S N Y ρ / 2 * (y ⬝ᵥ y)) →
      ∀ σ' : ℕ → H → Fin S → k → ℝ, (∀ n, Measurable (σ' n)) →
        ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (run act N) N w h ≤ ENNReal.ofReal (9 + 3456 * Fintype.card k ^ 2 / J.card) * ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h := by
  have d0 : 0 < Fintype.card k := Fintype.card_pos
  have hS0 : 0 < S := by omega
  set d := Fintype.card k with hd
  set b := S / (4 * d) with hb'
  have hb : 0 < b := Nat.div_pos hS (by omega)
  have b1 : 4 * (b * d) ≤ S := by have := Nat.div_mul_le_self S (4 * d); rw [← hb'] at this; linarith
  have b2 : S ≤ 8 * d * b := by
    have := Nat.lt_div_mul_add (a := S) (show 0 < 4 * d by omega)
    rw [← hb'] at this
    have h1 : 4 * d ≤ b * (4 * d) := Nat.le_mul_of_pos_left _ hb
    linarith
  obtain ⟨act, ha, hact⟩ := chain_direct (S := S) M hY hρ hb b1
  refine ⟨act, ha, fun N hN h J hJ hk σ' hσ' => (hact N hN h).trans ?_⟩
  have hj : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  have S0 : (0 : ℝ) < S := by exact_mod_cast hS0
  have q0 := Real.sqrt_nonneg (N * reach S ρ * ρ)
  rw [ENNReal.ofReal_add (mul_nonneg (by norm_num) (sure_nn h)) (by positivity), ENNReal.ofReal_add (by norm_num) (by positivity), add_mul]
  refine add_le_add ?_ (le_trans ?_ (mul_le_mul_right (chain_floor M hY hρ hS0 hN hσ' h J hk) _))
  · rw [ENNReal.ofReal_mul (by norm_num)]; exact mul_le_mul_right (first_doubt (chain_bends hρ) hY hσ' hN h) _
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  set q := √(N * reach S ρ * ρ)
  have b3 : 1 / (b : ℝ) ≤ 8 * d / S := by rw [div_le_div_iff₀ b0 S0]; have : (S : ℝ) ≤ 8 * d * b := by exact_mod_cast b2
                                          linarith
  have j1 : (1 : ℝ) / 2 ≤ (J.card - 1) / J.card := by rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
  calc 54 * (d : ℝ) * Y * q / b = 54 * d * Y * q * (1 / b) := by ring
    _ ≤ 54 * d * Y * q * (8 * d / S) := by gcongr
    _ = 864 * d ^ 2 * Y * q / S * (1 / 2) := by ring
    _ ≤ 864 * d ^ 2 * Y * q / S * ((J.card - 1) / J.card) := by gcongr
    _ = _ := by field_simp; ring
end Chain

/-! ### Who is in the class, and who isn't -/

section Class
variable {k ι H : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [DecidableEq ι] {Y ρ α C : ℝ} {L : ℕ}
open LeastPlan.Checks (lq aim lqtop lq_loss)

/-- **Every linear body with a square cost whose keys can be steered one by one is in the class**, `c = C α`: more acts than directions, and any pattern `c l • z` of the keys can be added for `C |c|² |z|²`. Any drift, any moves. -/
theorem steered_asks {A : ℕ → Matrix k ι ℝ} {b : ℕ → k → ℝ} (hY : 0 < Y) (hρ : 0 < ρ) (hL : Fintype.card k < L) (hC : 0 < C) (h0 : 0 ≤ α) (hα : ∀ z : ι → ℝ, ∑ l ∈ range L, (A l *ᵥ z) ⬝ᵥ (A l *ᵥ z) ≤ α * (z ⬝ᵥ z))
    (steer : ∀ (c : Fin L → ℝ) (z : k → ℝ), ∃ δ : ι → ℝ, (∀ l : Fin L, A l *ᵥ δ = c l • z) ∧ δ ⬝ᵥ δ ≤ C * (∑ l, c l ^ 2) * (z ⬝ᵥ z)) :
    Asks (lq L A b ρ) Y (lqtop L A b ρ) (fun w u o => LeastPlan.apart (lq L A b ρ) Y (aim L A ρ w) u o) () (C * α) (2 / (ρ * C * Y ^ 2)) where
  hc := by positivity
  hβ := by positivity
  one _ := rfl
  best m := ⟨aim L A ρ m, by have := lq_loss (b := b) (L := L) (A := A) hρ m (aim L A ρ m); simp at this; linarith⟩
  parts w u := by
    set z : ℕ → k → ℝ := fun l => A l *ᵥ (u - aim L A ρ w) with hz
    refine ⟨L, fun l => ρ * C / 2 * (z l ⬝ᵥ z l), fun l => (Y ^ 2)⁻¹ • vecMulVec (z l) (z l), fun i _ => ⟨mul_nonneg (by positivity) (self_nonneg' _), ?_, fun y => ?_, fun m u₀ t ht => ?_⟩, ?_, fun y => ?_⟩
    · have := sum_psd ({i} : Finset ℕ) z (by positivity : 0 ≤ (Y ^ 2)⁻¹); simpa using this
    · rw [one_form, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]
      have h1 : (z i ⬝ᵥ y) ^ 2 ≤ (z i ⬝ᵥ z i) * (y ⬝ᵥ y) := by simpa only [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ (z i) y
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans (le_of_eq ?_)
      field_simp
    · obtain ⟨c, c1, c2⟩ := unseen hL fun l => (lq L A b ρ).key l u₀ ()
      obtain ⟨δ, d1, d2⟩ := steer c (z i)
      rw [c1, mul_one] at d2
      set a := (u₀ - aim L A ρ m) ⬝ᵥ δ with hA
      obtain ⟨ε, e1, e2⟩ : ∃ ε : ℝ, ε ^ 2 = 1 ∧ ε * a ≤ 0 := by
        rcases le_total a 0 with h | h
        · exact ⟨1, by norm_num, by linarith⟩
        · exact ⟨-1, by norm_num, by linarith⟩
      have st := Real.sq_sqrt ht.le
      refine ⟨u₀ + (ε * √t) • δ, ?_, fun y => ?_⟩
      · rw [lq_loss hρ, lq_loss hρ]
        have e : u₀ + (ε * √t) • δ - aim L A ρ m = (u₀ - aim L A ρ m) + (ε * √t) • δ := by abel
        have e3 : ((u₀ - aim L A ρ m) + (ε * √t) • δ) ⬝ᵥ ((u₀ - aim L A ρ m) + (ε * √t) • δ) = (u₀ - aim L A ρ m) ⬝ᵥ (u₀ - aim L A ρ m) + 2 * √t * (ε * a) + ε ^ 2 * √t ^ 2 * (δ ⬝ᵥ δ) := by
          rw [hA]; simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm δ (u₀ - aim L A ρ m)]; ring
        rw [e, e3, e1, st]
        have h2 : 2 * √t * (ε * a) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) e2
        have h3 := mul_le_mul_of_nonneg_left d2 (by positivity : 0 ≤ ρ / 2 * t)
        nlinarith
      · have e : ∀ l : Fin L, ((lq L A b ρ).key l (u₀ + (ε * √t) • δ) () ⬝ᵥ y) ^ 2 = ((lq L A b ρ).key l u₀ () ⬝ᵥ y) ^ 2 + 2 * (ε * √t) * (z i ⬝ᵥ y) * (c l * ((lq L A b ρ).key l u₀ () ⬝ᵥ y)) + t * (z i ⬝ᵥ y) ^ 2 * c l ^ 2 := fun l => by
          have : (lq L A b ρ).key l (u₀ + (ε * √t) • δ) () = (lq L A b ρ).key l u₀ () + ((ε * √t) * c l) • z i := by simp only [lq, mulVec_add, mulVec_smul, d1, smul_smul, add_assoc]
          rw [this, add_dotProduct, smul_dotProduct, smul_eq_mul]
          linear_combination (c l * (z i ⬝ᵥ y)) ^ 2 * (√t ^ 2 * e1 + st)
        have c3 : ∑ l : Fin L, c l * ((lq L A b ρ).key l u₀ () ⬝ᵥ y) = 0 := by
          have := congrArg (· ⬝ᵥ y) c2; simpa only [sum_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct] using this
        rw [add_mulVec, dotProduct_add, Body.told, Body.told, form_sum, form_sum, smul_mulVec, smul_mulVec, dotProduct_smul, dotProduct_smul, form_vec]
        simp only [sum_range]
        simp only [e, sum_add_distrib, ← mul_sum, c1, c3, smul_eq_mul]
        exact le_of_eq (by ring)
    · rw [← mul_sum, lq_loss hρ]
      refine (mul_le_mul_of_nonneg_left (hα _) (by positivity)).trans (le_of_eq (by ring))
    · refine le_of_eq ?_
      have e : ∀ l, (lq L A b ρ).key l u () - (lq L A b ρ).key l (aim L A ρ w) () = z l := fun l => by simp only [lq, hz, mulVec_sub, add_sub_add_left_eq_sub]
      simp only [LeastPlan.apart, e]

/-- **One act an episode and two directions or more: not in the class**, whatever is taken for `F`, `Δ`, `c` and `β`. A single key can't tell what another one does and something across it. -/
theorem one_act_out (hY : 0 < Y) {i j : k} (hij : i ≠ j) {top : (k → ℝ) → ℝ} {F Δ c β} (D : Beside (lq 1 (fun _ => (1 : Matrix k k ℝ)) (fun _ => 0) ρ) Y F Δ) : ¬ Asks (lq 1 (fun _ => (1 : Matrix k k ℝ)) (fun _ => 0) ρ) Y top Δ () c β := fun A => by
  set B : Body k (k → ℝ) Unit 1 := lq 1 (fun _ => (1 : Matrix k k ℝ)) (fun _ => 0) ρ with hB
  have tell : ∀ u y : k → ℝ, y ⬝ᵥ B.told Y 1 u () *ᵥ y = (Y ^ 2)⁻¹ * (u ⬝ᵥ y) ^ 2 := fun u y => by
    rw [Body.told, form_sum, sum_range_one]; simp [hB, lq]
  have Y2 : 0 < (Y ^ 2)⁻¹ := by positivity
  set x : k → ℝ := Pi.single j 1 with hx
  have none : ∀ w u, x ⬝ᵥ Δ w u () *ᵥ x ≤ 0 := fun w u => by
    obtain ⟨n, e, Z, hi, -, hZ⟩ := A.parts w u
    refine (hZ x).trans ?_
    rw [sum_mulVec, dotProduct_sum]
    refine sum_nonpos fun a ha => ?_
    obtain ⟨-, z0, -, hv⟩ := hi a (mem_range.1 ha)
    obtain ⟨v, -, h2⟩ := hv 0 (Pi.single i 1) 1 one_pos
    have t1 := fun y => h2 y
    simp only [add_mulVec, dotProduct_add, one_smul, tell, single_dotProduct, one_mul] at t1
    have a1 := t1 (Pi.single i 1)
    have a2 := t1 (v j • Pi.single i 1 - v i • x)
    have p1 := psd_form z0 (Pi.single i 1)
    have p2 := psd_form z0 (v j • Pi.single i 1 - v i • x)
    have o : v ⬝ᵥ (v j • Pi.single i 1 - v i • x) = 0 := by simp [hx, dotProduct_sub]; ring
    have o2 : (v j • (Pi.single i 1 : k → ℝ) - v i • x) i = v j := by simp [hx, hij]
    rw [o, o2] at a2
    simp only [Pi.single_eq_same, dotProduct_single, mul_one, one_pow] at a1
    have vj : v j = 0 := by
      have : (Y ^ 2)⁻¹ * v j ^ 2 ≤ 0 := by linarith
      by_contra h0
      have := mul_pos Y2 (by positivity : 0 < v j ^ 2); linarith
    have vi : 0 < v i ^ 2 := by
      by_contra h0
      have : v i ^ 2 = 0 := le_antisymm (not_lt.1 h0) (sq_nonneg _)
      rw [single_dotProduct, one_mul] at a1 p1; rw [this] at a1; linarith
    rw [vj] at a2
    simp only [zero_smul, zero_sub, mulVec_neg, dotProduct_neg, neg_dotProduct, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul] at a2
    have : v i ^ 2 * (x ⬝ᵥ Z a *ᵥ x) ≤ 0 := by linarith
    by_contra h0
    have := mul_pos vi (not_le.1 h0); linarith
  have h1 := D.more 0 x () x
  have h2 := D.less 0 0 () x
  simp only [add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul, tell, zero_dotProduct] at h1 h2
  have n1 := none 0 x
  have n2 := none 0 0
  have : x ⬝ᵥ x = 1 := by simp [hx]
  rw [this] at h1
  linarith
end Class

end Checks
end ByDone
end Bamdp

#print axioms Bamdp.ByDone.Checks.first_doubt
#print axioms Bamdp.ByDone.Checks.by_counting
#print axioms Bamdp.ByDone.Checks.direct
#print axioms Bamdp.ByDone.Checks.chain_direct
#print axioms Bamdp.ByDone.Checks.chain_free
#print axioms Bamdp.ByDone.Checks.steered_asks
#print axioms Bamdp.ByDone.Checks.one_act_out
