import BamdpPricedEpisodes

/-!
# A reading of `BamdpPricedEpisodes`

**`Fits` in another body.** `chain_fits`: a chain of `L ≥ 2` places an episode, any cost between them (`walk`), any kicks that are 0 in the mean. The best way through it says nothing across one line of places (`sways`), a small sway there asks. `chain_loses`: the priced agent's loss. `chain_plain`: the same with every demand worked out but how warm the start is. No floor is proved for it.

**`k_of_d`.** `k_of_d_four`: at its own start belief the factor is 4, by `never_worse` alone, so nothing there comes from asking. `kicked`: a body that meets its demands for every long life. `comes_log`, `comes_flat`: what comes anyhow is a log if living shows it at a rate `f > 0`, and goes with `N` if not.

**"Live the best way by that."** `free_runs_off`, `even_price`: with acts free to go anywhere no way is best by the price once a belief is wider than that of `k_of_d`; the ways looked at do the holding. `same_choice`: on those, pricing all that is told picks as pricing `apart` does.

**`hasty`, `early_errs`.** They are sums of numbers. `hasty_truly`, `early_truly`: the priced agent itself does so, in a body with three acts.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace PricedEpisodes
namespace Checks
open Gaussian

/-! ### The round body at the belief of `k_of_d` -/

section Round
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y X p₀ f : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {P₀ : Matrix k k ℝ} {J : Finset k}

lemma sq_le_dot (y : k → ℝ) (j : k) : y j ^ 2 ≤ y ⬝ᵥ y := by
  simp only [dotProduct]; exact le_trans (le_of_eq (sq _)) (single_le_sum (f := fun l => y l * y l) (fun l _ => mul_self_nonneg _) (mem_univ j))

lemma sider_ok (M : Mind k H Y) : (∀ n, Measurable (sider M X a q n)) ∧ Priced (round a q) M axes (told_anyhow Y a q) 2 (apart Y a q) (fun h => Set.range fun i => sides M X i h) (sider M X a q) := by
  have ms : ∀ i : Option k, Measurable (sides M X i) := fun i => by
    have h1 : Measurable fun h => M.mean h + side X i := Measurable.of_eval fun j => ((measurable_pi_apply j).comp M.mmean).add_const _
    have h2 : Measurable fun h => M.mean h - side X i := Measurable.of_eval fun j => ((measurable_pi_apply j).comp M.mmean).sub_const _
    exact h1.prodMk h2
  have mT : ∀ o, Measurable fun u : (k → ℝ) × (k → ℝ) => apart Y a q u o := fun o => meas_matrix fun i j => by
    simp only [apart, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, Pi.sub_apply]
    have h1 : ∀ i, Measurable fun u : (k → ℝ) × (k → ℝ) => u.1 i - u.2 i := fun i => ((measurable_pi_apply i).comp measurable_fst).sub ((measurable_pi_apply i).comp measurable_snd)
    exact (((h1 i).mul (h1 j)).const_mul _).const_add _
  exact agent_ok (round a q) M axes (told_anyhow Y a q) 2 (apart Y a q) (sides M X) ms mT

/-- What living by the mean is sure to lose no more than. -/
lemma stays_le (hp : 0 < p₀) (hf : 0 ≤ f) {P : Matrix k k ℝ} (hP : P.PosDef) (h0 : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P *ᵥ y) (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (N : ℕ) :
    stays axes (told_anyhow Y a q) 2 N P ≤ J.card * (N / p₀) + comes J p₀ f N := by
  set F := told_anyhow Y a q with hF
  have hi := fun i => later_pos hP (anyhow_psd (Y := Y) (a := a) (q := q)) (by norm_num : (0 : ℝ) < 2) i
  have h1 : stays axes F 2 N P = ∑ j ∈ J, ∑ i ∈ range N, (later F 2 i P)⁻¹ j j + ∑ j ∈ Jᶜ, ∑ i ∈ range N, (later F 2 i P)⁻¹ j j := by
    rw [sum_add_sum_compl, sum_comm]; exact Finset.sum_congr rfl fun i _ => axes_doubt _
  rw [h1, comes]
  refine add_le_add ?_ ?_
  · refine (sum_le_card_nsmul _ _ (N / p₀) fun j _ => ?_).trans_eq (nsmul_eq_mul _ _)
    refine (sum_le_card_nsmul _ _ (1 / p₀) fun i _ => entry_le (hi i) hp j fun y => ?_).trans_eq (by rw [card_range, nsmul_eq_mul, mul_one_div])
    simp only [later, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
    have h3 : 0 ≤ (i : ℝ) / 2 * (y ⬝ᵥ F *ᵥ y) := mul_nonneg (by positivity) (by simpa using (anyhow_psd (Y := Y) (a := a) (q := q)).dotProduct_mulVec_nonneg y)
    linarith [h0 y, mul_le_mul_of_nonneg_left (sq_le_dot y j) hp.le]
  · refine (sum_le_card_nsmul _ _ (∑ i ∈ range N, 1 / (p₀ + i / 2 * f)) fun j hj => sum_le_sum fun i _ => entry_le (hi i) (by positivity) j fun y => ?_).trans_eq (nsmul_eq_mul _ _)
    have h7 : y j ^ 2 ≤ ∑ l ∈ Jᶜ, y l ^ 2 := single_le_sum (f := fun l => y l ^ 2) (fun l _ => sq_nonneg _) hj
    simp only [later, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
    have h8 := mul_le_mul_of_nonneg_left (sq_le_dot y j) hp.le
    have h9 : (i : ℝ) / 2 * (f * y j ^ 2) ≤ (i : ℝ) / 2 * (y ⬝ᵥ F *ᵥ y) := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left h7 hf).trans (hs y)) (by positivity)
    linarith [h0 y]

/-- **At the belief of `k_of_d` the factor is 4, not 14, and `3 X²` falls away**, from `never_worse` alone: that is what living by the mean is sure to lose. So nothing there comes from asking. -/
theorem k_of_d_four (M : Mind k H Y) (hY : 0 < Y) (hX : 0 < X) (hN : 0 < N) (hJ : J.Nonempty) (hf : 0 ≤ f) {σ : ℕ → H → (k → ℝ) × (k → ℝ)} (hσ : ∀ n, Measurable (σ n))
    (hq : ∀ i < a, ∀ j ∈ J, q i j = 0) (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (hw : ∀ y : k → ℝ, y ⬝ᵥ told_anyhow Y a q *ᵥ y ≤ √N / Y / 2 * (y ⬝ᵥ y))
    (hX1 : X ^ 2 ≤ Y * √N / 4) {h : H} (h0 : M.mean h = 0) (hC : M.C h = (Y / √N) • 1) :
    ∫⁻ w, M.bel h w * (round a q).lose M (peak a q) (sider M X a q) N w h ≤
      ENNReal.ofReal 4 * (∫⁻ w, M.bel h w * (round a q).lose M (peak a q) σ N w h) + ENNReal.ofReal (comes J (√N / Y) f N) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN'
  have r0 : 0 < √(N : ℝ) / Y := by positivity
  have hP : (M.C h)⁻¹ = (√N / Y) • (1 : Matrix k k ℝ) := by
    rw [hC]
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, one_mul, show Y / √(N : ℝ) * (√N / Y) = 1 by field_simp, one_smul]
  have form : ∀ y : k → ℝ, y ⬝ᵥ ((√N / Y) • (1 : Matrix k k ℝ)) *ᵥ y = √N / Y * (y ⬝ᵥ y) := fun y => by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have Q := round_fits (a := a) (q := q) (P₀ := (√N / Y) • 1) M hY hX hN hJ r0 hf (PosDef.one.smul r0) (fun y => (form y).ge) (fun j y => by
    rw [form]
    have h2 : 2 * X ^ 2 / Y ^ 2 ≤ √N / Y / 2 := by
      rw [div_le_iff₀ (by positivity)]
      calc 2 * X ^ 2 ≤ 2 * (Y * √N / 4) := by linarith
        _ = _ := by field_simp; ring
    have h3 : 2 * X ^ 2 / Y ^ 2 * y j ^ 2 ≤ √N / Y / 2 * (y ⬝ᵥ y) := mul_le_mul h2 (sq_le_dot y j) (sq_nonneg _) (by positivity)
    linarith [hw y]) hs
  obtain ⟨h1, h2⟩ := sider_ok (X := X) (a := a) (q := q) M
  have up := never_worse Q h1 h2 N le_rfl h (fun y => by rw [hP])
  have low := any_loses (a := a) (q := q) (J := J) M hY hN hq hσ (h := h) (fun j _ => by rw [hP]; simp) (fun j _ => by rw [h0, hC]; simp)
  have c0 : 0 ≤ comes J (√N / Y) f N := mul_nonneg (by positivity) (sum_nonneg fun i _ => by positivity)
  have st := stays_le (J := J) (a := a) (q := q) r0 hf (M.pos h).inv (fun y => by rw [hP, form]) hs N
  have e : (N : ℝ) / (√N / Y) = Y * √N := by field_simp; rw [Real.sq_sqrt hN'.le]
  rw [e] at st
  refine up.trans ((ENNReal.ofReal_le_ofReal (by linarith : _ ≤ 4 * (J.card * Y * √N / 4) + comes J (√N / Y) f N)).trans ?_)
  rw [ENNReal.ofReal_add (by positivity) c0, ENNReal.ofReal_mul (by norm_num)]
  exact add_le_add (mul_le_mul_right low _) le_rfl

lemma sum_log {κ P f : ℝ} (hκ : 0 ≤ κ) (hP : 0 < P) (hf : 0 < f) (n : ℕ) : ∑ j ∈ range (n + 1), κ / (P + j * f) ≤ κ / P + κ / f * Real.log ((P + n * f) / P) := by
  induction n with
  | zero => simp [hP.ne']
  | succ n ih =>
    rw [sum_range_succ]
    have h1 : 0 < P + n * f := by positivity
    have h2 : 0 < P + ((n + 1 : ℕ) : ℝ) * f := by positivity
    have h3 := Real.one_sub_inv_le_log_of_pos (div_pos h2 h1)
    rw [Real.log_div h2.ne' h1.ne'] at h3
    rw [Real.log_div h1.ne' hP.ne'] at ih
    rw [Real.log_div h2.ne' hP.ne']
    have h4 : κ / (P + ((n + 1 : ℕ) : ℝ) * f) = κ / f * (1 - ((P + ((n + 1 : ℕ) : ℝ) * f) / (P + n * f))⁻¹) := by
      push_cast at h2 ⊢; field_simp; ring
    have h5 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ κ / f)
    rw [h4]; linarith

/-- `comes` is a log where living shows `f > 0`, -/
lemma comes_log (hp : 0 < p₀) (hf : 0 < f) (N) : comes J p₀ f N ≤ Jᶜ.card * (1 / p₀ + 2 / f * Real.log (1 + N * f / (2 * p₀))) := by
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  cases N with
  | zero => simp; positivity
  | succ n =>
    have h := sum_log (κ := 1) zero_le_one hp (by positivity : 0 < f / 2) n
    have e : ∑ i ∈ range (n + 1), 1 / (p₀ + i / 2 * f) = ∑ i ∈ range (n + 1), 1 / (p₀ + i * (f / 2)) := Finset.sum_congr rfl fun i _ => by ring_nf
    rw [e]; refine h.trans (add_le_add_right ?_ _)
    rw [show 1 / (f / 2) = 2 / f by field_simp]
    refine mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) ?_) (by positivity)
    rw [div_le_iff₀ hp]; push_cast; field_simp; nlinarith

/-- **and as much as the open ones where it shows nothing**, `f = 0`, which `round_loses` and `k_of_d` allow: at `p₀ = √N / Y` it is `Y √N` a direction. -/
lemma comes_flat (N) : comes J p₀ 0 N = Jᶜ.card * (N / p₀) := by simp [comes, div_eq_mul_inv]

/-! ### What is priced in the round body -/

/-- **On the ways it looks at, pricing every act chooses as `apart` does**: all that is told is more than `apart` by the same for each of them. So the agent is one that is paid `φ · m + φ · G φ / Y²` an act after all. -/
theorem same_choice (M : Mind k H Y) (G : Matrix k k ℝ) (i : Option k) (h : H) :
    (round a q).worth ((round a q).told Y (a + 2)) G (M.mean h) (sides M X i h) = (round a q).worth (apart Y a q) G (M.mean h) (sides M X i h) + 2 / Y ^ 2 * (M.mean h ⬝ᵥ G *ᵥ M.mean h) := by
  have e : (round a q).told Y (a + 2) (sides M X i h) () = apart Y a q (sides M X i h) () + (2 / Y ^ 2) • vecMulVec (M.mean h) (M.mean h) := by
    rw [round_told, apart_is]
    ext x y
    simp only [sides, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, Pi.add_apply, Pi.sub_apply, smul_eq_mul]; ring
  rw [Body.worth, Body.worth, round_shows, round_shows, e, mul_add, trace_add, mul_smul_comm, trace_smul, trace_mul_comm G (vecMulVec _ _), trace_form, smul_eq_mul]; ring

/-- **But free to look at every way it has no best one**: where the price in some direction is more than `Y² / 2`, two acts far apart are worth any amount. -/
theorem free_runs_off (hY : 0 < Y) (G : Matrix k k ℝ) (m z : k → ℝ) (hz : Y ^ 2 / 2 * (z ⬝ᵥ z) < z ⬝ᵥ G *ᵥ z) (A : ℝ) : ∃ u, A < (round a q).worth ((round a q).told Y (a + 2)) G m u := by
  set d := 2 / Y ^ 2 * (z ⬝ᵥ G *ᵥ z) - z ⬝ᵥ z with hd
  have hd0 : 0 < d := by
    have : 2 / Y ^ 2 * (Y ^ 2 / 2 * (z ⬝ᵥ z)) < 2 / Y ^ 2 * (z ⬝ᵥ G *ᵥ z) := mul_lt_mul_of_pos_left hz (by positivity)
    have e : 2 / Y ^ 2 * (Y ^ 2 / 2 * (z ⬝ᵥ z)) = z ⬝ᵥ z := by field_simp
    rw [e] at this; linarith
  set b := anyhow a q ⬝ᵥ m + (G * told_anyhow Y a q).trace with hb
  set s := √((|A - b| + 1) / d) with hs
  have hs2 : s ^ 2 = (|A - b| + 1) / d := Real.sq_sqrt (by positivity)
  refine ⟨(s • z, -(s • z)), ?_⟩
  have e : (round a q).worth ((round a q).told Y (a + 2)) G m (s • z, -(s • z)) = b + s ^ 2 * d := by
    have ek : (round a q).keys (s • z, -(s • z)) = anyhow a q := by
      simp only [Body.keys, univ_unique, sum_singleton, round, one_smul, sum_range_succ', anyhow]; abel
    rw [Body.worth, Body.pay, ek, round_shows, round_told]
    simp only [round, mul_add, trace_add, mul_smul_comm, trace_smul, trace_mul_comm G (vecMulVec _ _), trace_form, smul_eq_mul, mulVec_neg, mulVec_smul, dotProduct_neg, neg_dotProduct, dotProduct_smul, smul_dotProduct]
    rw [hb, hd]; field_simp; ring
  rw [e, hs2, div_mul_cancel₀ _ hd0.ne']
  linarith [le_abs_self (A - b)]

/-- The price at an even belief where nothing comes anyhow: more than `Y² / 2` as soon as `p² Y² < n`, so at any belief wider than that of `k_of_d`. -/
lemma even_price {p : ℝ} (hp : 0 < p) (n : ℕ) (z : k → ℝ) : z ⬝ᵥ price axes 0 2 n (p • (1 : Matrix k k ℝ)) *ᵥ z = n / (2 * p ^ 2) * (z ⬝ᵥ z) := by
  have h2 : √2 ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
  have hi : (p • (1 : Matrix k k ℝ))⁻¹ = p⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hp.ne', one_smul])
  have e : ∀ l, (z ⬝ᵥ (p⁻¹ • (1 : Matrix k k ℝ)) *ᵥ axes l) ^ 2 = 2 / p ^ 2 * (z l * z l) := fun l => by
    rw [smul_mulVec, one_mulVec, dotProduct_smul, axes, dotProduct_single, smul_eq_mul]
    rw [mul_pow, mul_pow, h2]; field_simp
  rw [simple_price, hi]
  simp only [e]
  rw [← mul_sum, dotProduct]; ring
end Round

section Kicked
variable {d : ℕ} {H : Type*} [MeasurableSpace H] {Y κ : ℝ} {N : ℕ} {J : Finset (Fin d)}

/-- A kick of size `κ` along each axis that isn't in `J`, once an episode. -/
def kicks (κ : ℝ) (J : Finset (Fin d)) (i : ℕ) : Fin d → ℝ := fun j => if (j : ℕ) = i ∧ j ∉ J then κ else 0

lemma kicks_tell (y : Fin d → ℝ) : y ⬝ᵥ told_anyhow Y d (kicks κ J) *ᵥ y = κ ^ 2 / Y ^ 2 * ∑ j ∈ Jᶜ, y j ^ 2 := by
  have e : ∀ i : Fin d, y ⬝ᵥ ((Y ^ 2)⁻¹ • vecMulVec (kicks κ J i) (kicks κ J i)) *ᵥ y = κ ^ 2 / Y ^ 2 * if i ∈ Jᶜ then y i ^ 2 else 0 := fun i => by
    rw [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, dotProduct, Finset.sum_eq_single i (fun j _ hj => by simp [kicks, Fin.val_inj, hj]) (by simp)]
    by_cases h : i ∈ J <;> simp [kicks, h]; ring
  rw [told_anyhow, sum_range, sum_mulVec, dotProduct_sum]
  simp only [e]
  rw [← mul_sum, sum_ite_mem, univ_inter]

/-- **All that `k_of_d` asks is met by one body with kicks in some directions, for every long life**: `N ≥ 4 d` and `√N ≥ 2 κ² / Y`. So its demand on what living shows doesn't shut out the case it is about. What is left beside 4 times any other agent's loss is a log, with nothing hidden. -/
theorem kicked (M : Mind (Fin d) H Y) (hY : 0 < Y) (hκ : 0 < κ) (hJ : J.Nonempty) (hN : 4 * d ≤ N) (hN2 : 2 * κ ^ 2 ≤ Y * √N) {σ : ℕ → H → (Fin d → ℝ) × (Fin d → ℝ)} (hσ : ∀ n, Measurable (σ n)) {h : H} (h0 : M.mean h = 0) (hC : M.C h = (Y / √N) • 1) :
    ∫⁻ w, M.bel h w * (round d (kicks κ J)).lose M (peak d (kicks κ J)) (sider M √(d * (Y / √N)) d (kicks κ J)) N w h ≤
      ENNReal.ofReal 4 * (∫⁻ w, M.bel h w * (round d (kicks κ J)).lose M (peak d (kicks κ J)) σ N w h) + ENNReal.ofReal (Jᶜ.card * (Y / √N + 2 * Y ^ 2 / κ ^ 2 * Real.log (1 + √N * κ ^ 2 / (2 * Y)))) := by
  obtain ⟨j₀, -⟩ := id hJ
  have hd : 0 < d := j₀.pos
  have hN0 : 0 < N := by omega
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN0
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN'
  have ss : √(N : ℝ) * √N = N := Real.mul_self_sqrt hN'.le
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hNd : (4 : ℝ) * d ≤ N := by exact_mod_cast hN
  have X2 : √(d * (Y / √(N : ℝ))) ^ 2 = d * (Y / √N) := Real.sq_sqrt (by positivity)
  have hw : ∀ y : Fin d → ℝ, y ⬝ᵥ told_anyhow Y d (kicks κ J) *ᵥ y ≤ √N / Y / 2 * (y ⬝ᵥ y) := fun y => by
    rw [kicks_tell]
    have h1 : ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ y := by
      rw [dotProduct]; exact (sum_le_univ_sum_of_nonneg fun j => sq_nonneg _).trans_eq (Finset.sum_congr rfl fun j _ => sq _)
    refine mul_le_mul ?_ h1 (sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
    rw [div_div, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  have h1 := k_of_d_four (X := √(d * (Y / √(N : ℝ)))) (a := d) (q := kicks κ J) (f := κ ^ 2 / Y ^ 2) M hY (by positivity) hN0 hJ (by positivity) hσ
    (fun i _ j hj => by simp [kicks, hj]) (fun y => by rw [kicks_tell]) hw (by rw [X2, mul_div_assoc', div_le_div_iff₀ s0 (by norm_num)]; nlinarith) h0 hC
  refine h1.trans (add_le_add_right (ENNReal.ofReal_le_ofReal ((comes_log (J := J) (by positivity) (by positivity) N).trans_eq ?_)) _)
  congr 2
  · field_simp
  · congr 1
    · field_simp
    · congr 2; field_simp; rw [Real.sq_sqrt hN'.le]
end Kicked

/-! ### `hasty` and `early_errs`, as an agent's own choice -/

section Posts
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {c t : Fin 3 → ℝ}

/-- One direction, three acts an episode. The first goes to `x` and is paid `x v - x² / 2`. The two others go to either side, as far as tells `t i` in all, and cost `c i`: three such strays to choose from. -/
noncomputable def posts (Y : ℝ) (c t : Fin 3 → ℝ) : Body Unit (ℝ × Fin 3) Unit 3 where
  p _ _ := 1
  key l u _ := fun _ => match l with
    | 0 => u.1
    | 1 => Y * √(t u.2 / 2)
    | _ => -(Y * √(t u.2 / 2))
  fare u := u.1 ^ 2 / 2 + c u.2
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey l _ := Measurable.of_eval fun _ => by
    have h : Measurable fun u : ℝ × Fin 3 => Y * √(t u.2 / 2) := (measurable_of_finite fun i : Fin 3 => Y * √(t i / 2)).comp measurable_snd
    match l with
    | 0 => exact measurable_fst
    | 1 => exact h
    | _ + 2 => exact h.neg
  mfare := ((measurable_fst.pow_const 2).div_const _).add ((measurable_of_finite c).comp measurable_snd)

/-- The best an episode can pay, if a way that costs nothing more is there: it bends by 1. -/
noncomputable def crest (v : Unit → ℝ) : ℝ := v () ^ 2 / 2

lemma crest_meas : Measurable crest := ((measurable_pi_apply ()).pow_const 2).div_const _

lemma posts_loss (v : Unit → ℝ) (u) : crest v - (posts Y c t).pay v u = (v () - u.1) ^ 2 / 2 + c u.2 := by
  have e : (posts Y c t).keys u () = u.1 := by
    simp [Body.keys, posts, sum_range_succ]
  rw [Body.pay, dotProduct]
  simp only [univ_unique, sum_singleton, PUnit.default_eq_unit, e, crest]
  simp only [posts]; ring

lemma posts_told (hY : 0 < Y) (ht : ∀ i, 0 ≤ t i) (u o) : (posts Y c t).told Y 3 u o () () = u.1 ^ 2 / Y ^ 2 + t u.2 := by
  have h := Real.sq_sqrt (by have := ht u.2; positivity : 0 ≤ t u.2 / 2)
  simp only [Body.told, sum_range_succ, range_zero, sum_empty, zero_add, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, posts, smul_eq_mul]
  field_simp
  linear_combination 2 * Y ^ 2 * h

/-- The bend of `crest`. -/
def line : Unit → Unit → ℝ := fun _ _ => 1

lemma line_price {p τ : ℝ} (n : ℕ) {P : Matrix Unit Unit ℝ} (hP : P () () = p) : price line 0 τ n P () () = n / (2 * τ * p ^ 2) := by
  have hi : P⁻¹ () () = p⁻¹ := by
    rw [Matrix.inv_def, Matrix.adjugate_subsingleton, Matrix.det_unique]; simp [Ring.inverse_eq_inv', hP]
  have h := simple_price (g := line) (τ := τ) (P := P) n (fun _ => 1)
  simp only [mulVec, dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit, one_mul, mul_one, line, hi] at h
  rw [h]; ring

variable (M : Mind Unit H Y)

/-- What the ways at the mean are worth where the mean is 0. -/
lemma posts_worth (hY : 0 < Y) (ht : ∀ i, 0 ≤ t i) (G : Matrix Unit Unit ℝ) {m : Unit → ℝ} (hm : m = 0) (i : Fin 3) : (posts Y c t).worth ((posts Y c t).told Y 3) G m (m (), i) = G () () * t i - c i := by
  have h1 := posts_loss (Y := Y) (c := c) (t := t) m (m (), i)
  have h2 := posts_told (c := c) hY ht (m (), i) ()
  have h3 : (posts Y c t).shows ((posts Y c t).told Y 3) (m (), i) = (posts Y c t).told Y 3 (m (), i) () := by simp [Body.shows, posts]
  rw [Body.worth, h3, Matrix.trace, Fintype.sum_unique, Matrix.diag_apply, Matrix.mul_apply, Fintype.sum_unique]
  simp only [PUnit.default_eq_unit, h2]
  subst hm
  simp only [crest, Pi.zero_apply, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, zero_add, zero_sub] at h1 ⊢
  linarith

/-- **An agent that prices takes the way worth most**, and pays what it costs. -/
lemma takes (hY : 0 < Y) (ht : ∀ i, 0 ≤ t i) {τ : ℝ} {σ : ℕ → H → ℝ × Fin 3} (hσ : ∀ n, Measurable (σ n)) (hP : Priced (posts Y c t) M line 0 τ ((posts Y c t).told Y 3) (fun h => Set.range fun i => (M.mean h (), i)) σ)
    {h : H} (hm : M.mean h = 0) (n : ℕ) (i : Fin 3) (hi : ∀ j ≠ i, price line 0 τ n (M.C h)⁻¹ () () * t j - c j < price line 0 τ n (M.C h)⁻¹ () () * t i - c i) :
    σ n h = (0, i) ∧ ENNReal.ofReal (c i) ≤ ∫⁻ w, M.bel h w * (posts Y c t).lose M crest σ (n + 1) w h := by
  obtain ⟨⟨j, hj⟩, h2⟩ := hP n h
  have hj' : (M.mean h (), j) = σ n h := hj
  have h3 := h2 _ ⟨i, rfl⟩
  rw [← hj'] at h3
  rw [posts_worth hY ht _ hm, posts_worth hY ht _ hm] at h3
  have e : j = i := by by_contra hh; exact absurd (hi j hh) (not_lt.2 h3)
  subst e
  rw [hm] at hj'
  refine ⟨hj'.symm, ?_⟩
  rw [Body.lose_mean _ M crest_meas hσ]
  refine le_trans ?_ le_self_add
  calc _ = ∫⁻ w, M.bel h w * ENNReal.ofReal (c j) := by rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
    _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (by rw [posts_loss, ← hj']; have := sq_nonneg (w () - (0 : Unit → ℝ) ()); simp only at this ⊢; linarith)) _

/-- **Living one way at the mean, all life**, loses what the filter says. -/
lemma steady (hY : 0 < Y) (hc : ∀ i, 0 ≤ c i) (ht : ∀ i, 0 ≤ t i) (i : Fin 3) (n : ℕ) : ∀ (h : H) {p : ℝ}, 0 < p → p ≤ (M.C h)⁻¹ () () →
    ∫⁻ w, M.bel h w * (posts Y c t).lose M crest (fun _ h => (M.mean h (), i)) n w h ≤ ENNReal.ofReal (∑ j ∈ range n, (1 / 2 * (1 / (p + j * t i)) + c i)) := by
  have hσ : ∀ _ : ℕ, Measurable fun h => (M.mean h (), i) := fun _ => ((measurable_pi_apply ()).comp M.mmean).prodMk measurable_const
  induction n with
  | zero => intro h p _ _; simp [Body.lose]
  | succ n ih =>
    intro h p hp hh
    have hi := ht i; have hci := hc i
    rw [Body.lose_mean _ M crest_meas hσ, sum_range_succ', add_comm (∑ j ∈ range n, _)]
    rw [ENNReal.ofReal_add (by positivity) (sum_nonneg fun j _ => by positivity)]
    refine add_le_add ?_ ?_
    · have h2 : 0 < M.C h () () := by simpa [mulVec, dotProduct] using (M.pos h).dotProduct_mulVec_pos (x := fun _ => (1 : ℝ)) (by intro hh; simpa using congrFun hh ())
      have hC : M.C h () () ≤ 1 / p := by
        have h1 : (M.C h)⁻¹ () () = (M.C h () ())⁻¹ := by rw [Matrix.inv_def, Matrix.adjugate_subsingleton, Matrix.det_unique]; simp [Ring.inverse_eq_inv']
        rw [h1] at hh
        rw [le_div_iff₀ hp]
        calc _ ≤ M.C h () () * (M.C h () ())⁻¹ := mul_le_mul_of_nonneg_left hh h2.le
          _ = 1 := mul_inv_cancel₀ h2.ne'
      have sq := M.square hY h (fun _ => 1) (M.mean h ())
      simp only [dotProduct, mulVec, univ_unique, sum_singleton, PUnit.default_eq_unit, one_mul, mul_one, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_add] at sq
      have mm : Measurable fun w : Unit → ℝ => M.bel h w * ENNReal.ofReal ((w () - M.mean h ()) ^ 2) := (M.bel_meas h).mul (((measurable_pi_apply ()).sub_const _).pow_const 2).ennreal_ofReal
      calc _ = ∫⁻ w, (ENNReal.ofReal (1 / 2) * (M.bel h w * ENNReal.ofReal ((w () - M.mean h ()) ^ 2)) + M.bel h w * ENNReal.ofReal (c i)) := lintegral_congr fun w => by
            rw [posts_loss]
            simp only
            rw [ENNReal.ofReal_add (by positivity) hci, show (w () - M.mean h ()) ^ 2 / 2 = 1 / 2 * (w () - M.mean h ()) ^ 2 by ring, ENNReal.ofReal_mul (by norm_num)]; ring
        _ = ENNReal.ofReal (1 / 2) * ENNReal.ofReal (M.C h () ()) + ENNReal.ofReal (c i) := by
            rw [lintegral_add_left (mm.const_mul _), lintegral_const_mul _ mm, sq, lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
        _ ≤ _ := by
            rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (mul_nonneg (by norm_num) h2.le) hci]
            refine ENNReal.ofReal_le_ofReal ?_
            simp only [Nat.cast_zero, zero_mul, add_zero]; linarith
    · simp only [posts, univ_unique, sum_singleton, ENNReal.ofReal_one, one_mul]
      refine Body.onward (posts Y c t) M hY (Body.lose_meas _ M crest_meas hσ n) _ _ 3 h fun h' e => ?_
      have e2 : p + t i ≤ (M.C h')⁻¹ () () := by
        rw [e, Matrix.add_apply, posts_told hY ht]
        have : 0 ≤ (M.mean h ()) ^ 2 / Y ^ 2 := by positivity
        simp only; linarith
      refine (ih h' (by positivity) e2).trans_eq (congrArg _ (Finset.sum_congr rfl fun j _ => ?_))
      push_cast; ring_nf

/-- **`hasty`, truly the agent's own choice**: `P = 1`, mean 0, `τ = 2`, 1001 episodes. By the price as it is, with all that is told counted, it takes the way that costs 200 and tells 1, and has lost 200 at once. Living the way that costs .01 and tells .1, always at the mean, loses less than 35 in the whole life. -/
theorem hasty_truly (hY : 0 < Y) {σ : ℕ → H → ℝ × Fin 3} (hσ : ∀ n, Measurable (σ n))
    (hP : Priced (posts Y ![200, 1 / 100, 0] ![1, 1 / 10, 0]) M line 0 2 ((posts Y ![200, 1 / 100, 0] ![1, 1 / 10, 0]).told Y 3) (fun h => Set.range fun i => (M.mean h (), i)) σ)
    {h : H} (hm : M.mean h = 0) (hC : (M.C h)⁻¹ () () = 1) :
    σ 1000 h = (0, 0) ∧ 200 ≤ ∫⁻ w, M.bel h w * (posts Y ![200, 1 / 100, 0] ![1, 1 / 10, 0]).lose M crest σ 1001 w h ∧
      ∫⁻ w, M.bel h w * (posts Y ![200, 1 / 100, 0] ![1, 1 / 10, 0]).lose M crest (fun _ h => (M.mean h (), 1)) 1001 w h ≤ 35 := by
  have ht : ∀ i, 0 ≤ (![1, 1 / 10, 0] : Fin 3 → ℝ) i := fun i => by fin_cases i <;> norm_num
  have hc : ∀ i, 0 ≤ (![200, 1 / 100, 0] : Fin 3 → ℝ) i := fun i => by fin_cases i <;> norm_num
  obtain ⟨h1, h2⟩ := takes M hY ht hσ hP hm 1000 0 (fun j hj => by
    rw [line_price 1000 hC]
    fin_cases j
    · exact absurd rfl hj
    · norm_num
    · norm_num)
  refine ⟨h1, by simpa using h2, (steady M hY hc ht 1 1001 h one_pos hC.ge).trans ?_⟩
  have h3 := hasty.2
  have h4 : ((∑ i ∈ range 1001, (1 / 2 * (1 / (1 + (i : ℚ) / 10)) + 1 / 100) : ℚ) : ℝ) < 35 := by exact_mod_cast h3
  rw [show (35 : ℝ≥0∞) = ENNReal.ofReal 35 by simp]
  refine ENNReal.ofReal_le_ofReal (le_of_eq_of_le (Finset.sum_congr rfl fun i _ => ?_) (by push_cast at h4; exact h4.le))
  simp only [Matrix.cons_val_one, Matrix.cons_val_zero]; ring

/-- **`early_errs`, truly the agent's own choice**: a way that tells `T > τ p` is taken at any cost `e` below its price, `n T / (2 τ p²)`. Never asking at all loses no more than `(n + 1) / (2 p)`. So the agent can lose nearly `T / (τ p)` times that. -/
theorem early_truly (hY : 0 < Y) {p τ T e : ℝ} (hp : 0 < p) (hT : 0 ≤ T) (he : 0 ≤ e) (n : ℕ) (h1 : e < n / (2 * τ * p ^ 2) * T) {σ : ℕ → H → ℝ × Fin 3} (hσ : ∀ n, Measurable (σ n))
    (hP : Priced (posts Y ![e, 0, 0] ![T, 0, 0]) M line 0 τ ((posts Y ![e, 0, 0] ![T, 0, 0]).told Y 3) (fun h => Set.range fun i => (M.mean h (), i)) σ)
    {h : H} (hm : M.mean h = 0) (hC : (M.C h)⁻¹ () () = p) :
    σ n h = (0, 0) ∧ ENNReal.ofReal e ≤ ∫⁻ w, M.bel h w * (posts Y ![e, 0, 0] ![T, 0, 0]).lose M crest σ (n + 1) w h ∧
      ∫⁻ w, M.bel h w * (posts Y ![e, 0, 0] ![T, 0, 0]).lose M crest (fun _ h => (M.mean h (), 1)) (n + 1) w h ≤ ENNReal.ofReal ((n + 1) / (2 * p)) := by
  have ht : ∀ i, 0 ≤ (![T, 0, 0] : Fin 3 → ℝ) i := fun i => by fin_cases i <;> simp [hT]
  have hc : ∀ i, 0 ≤ (![e, 0, 0] : Fin 3 → ℝ) i := fun i => by fin_cases i <;> simp [he]
  obtain ⟨h2, h3⟩ := takes M hY ht hσ hP hm n 0 (fun j hj => by
    rw [line_price n hC]
    fin_cases j
    · exact absurd rfl hj
    · simpa using h1
    · simpa using h1)
  refine ⟨h2, by simpa using h3, (steady M hY hc ht 1 (n + 1) h hp hC.ge).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))⟩
  simp only [Matrix.cons_val_one, Matrix.cons_val_zero, mul_zero, add_zero, sum_const, card_range, nsmul_eq_mul]
  push_cast; field_simp

/-- Such an agent there is. -/
lemma posts_agent (τ : ℝ) : ∃ σ : ℕ → H → ℝ × Fin 3, (∀ n, Measurable (σ n)) ∧ Priced (posts Y c t) M line 0 τ ((posts Y c t).told Y 3) (fun h => Set.range fun i => (M.mean h (), i)) σ := by
  refine ⟨_, agent_ok (posts Y c t) M line 0 τ ((posts Y c t).told Y 3) (fun i h => (M.mean h (), i)) (fun i => ((measurable_pi_apply ()).comp M.mmean).prodMk measurable_const) fun o => meas_matrix fun a b => ?_⟩
  simp only [Body.told, Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  exact Finset.measurable_sum _ fun l _ => (((measurable_pi_apply a).comp ((posts Y c t).mkey l o)).mul ((measurable_pi_apply b).comp ((posts Y c t).mkey l o))).const_mul _
end Posts

/-! ### A chain of places, with real episodes -/

section Chain
variable {k O H : Type*} [Fintype k] [DecidableEq k] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y X p₀ f η : ℝ} {A : Matrix (Fin L) (Fin L) ℝ} {r : O → ℝ} {ξ : O → Fin L → k → ℝ} {c : Fin L → ℝ} {P₀ F : Matrix k k ℝ} {J : Finset k}

/-- What a walk costs, one direction by itself: `x l` the places of an episode, `q x² / 2` for being there and `ρ (x l - α x (l - 1))² / 2` for the push, from 0 at the start of each episode. -/
def walk (L : ℕ) (α q ρ : ℝ) : Matrix (Fin L) (Fin L) ℝ :=
  q • 1 + ρ • ((1 - α • Matrix.of fun i j : Fin L => if (j : ℕ) + 1 = i then (1 : ℝ) else 0)ᵀ * (1 - α • Matrix.of fun i j : Fin L => if (j : ℕ) + 1 = i then (1 : ℝ) else 0))

lemma walk_form (α q ρ : ℝ) (x : Fin L → ℝ) : x ⬝ᵥ walk L α q ρ *ᵥ x = ∑ l, (q * x l ^ 2 + ρ * (x l - α * ∑ j : Fin L, if (j : ℕ) + 1 = l then x j else 0) ^ 2) := by
  rw [walk, add_mulVec, dotProduct_add, smul_mulVec, one_mulVec, dotProduct_smul, smul_mulVec, dotProduct_smul, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, sum_add_distrib, ← mul_sum, ← mul_sum]
  have e : ∀ l, ((1 - α • Matrix.of fun i j : Fin L => if (j : ℕ) + 1 = i then (1 : ℝ) else 0) *ᵥ x) l = x l - α * ∑ j : Fin L, if (j : ℕ) + 1 = l then x j else 0 := fun l => by
    rw [sub_mulVec, one_mulVec, smul_mulVec]; simp [mulVec, dotProduct]
  simp only [dotProduct, e, smul_eq_mul, ← sq]

lemma walk_pos {α q ρ : ℝ} (hq : 0 < q) (hρ : 0 ≤ ρ) : (walk L α q ρ).PosDef :=
  (PosDef.one.smul hq).add_posSemidef (PosSemidef.smul (by rw [← conjTranspose_eq_transpose_of_trivial]; exact posSemidef_conjTranspose_mul_self _) hρ)

/-- **A body with a chain of places.** A way is the places `u l` an episode is meant to go through, `L` of them, each paid `u l · v`. They cost `A` in each direction, by the push from place to place (`walk`). Chance puts the places off by `ξ o`. -/
noncomputable def chain (A : Matrix (Fin L) (Fin L) ℝ) (r : O → ℝ) (ξ : O → Fin L → k → ℝ) (h0 : ∀ o, 0 ≤ r o) (h1 : ∑ o, r o = 1) : Body k (Fin L → k → ℝ) O L where
  p _ o := r o
  key l u o := if h : l < L then u ⟨l, h⟩ + ξ o ⟨l, h⟩ else 0
  fare u := 1 / 2 * ∑ j, (fun l => u l j) ⬝ᵥ A *ᵥ fun l => u l j
  nn _ o := h0 o
  one _ := h1
  mp _ := measurable_const
  mkey l o := by
    by_cases h : l < L
    · simp only [h, dite_true]; exact (measurable_pi_apply _).add_const _
    · simp only [h, dite_false]; exact measurable_const
  mfare := by
    refine (Finset.measurable_sum _ fun j _ => ?_).const_mul _
    have m1 : Measurable fun (u : Fin L → k → ℝ) (l : Fin L) => u l j := Measurable.of_eval fun l => (measurable_pi_apply j).comp (measurable_pi_apply l)
    exact meas_dot m1 (meas_mulVec measurable_const m1)

/-- How the best places of an episode lie, for a `v` of 1, -/
noncomputable def shape (A : Matrix (Fin L) (Fin L) ℝ) : Fin L → ℝ := A⁻¹ *ᵥ fun _ => 1
/-- and how the best pay bends. -/
noncomputable def bend (A : Matrix (Fin L) (Fin L) ℝ) : ℝ := (fun _ => 1) ⬝ᵥ shape A

/-- The mean of the sum of the kicks. -/
def drift (r : O → ℝ) (ξ : O → Fin L → k → ℝ) : k → ℝ := ∑ o, r o • ∑ l, ξ o l

/-- The best pay. -/
noncomputable def summit (A : Matrix (Fin L) (Fin L) ℝ) (r : O → ℝ) (ξ : O → Fin L → k → ℝ) (v : k → ℝ) : ℝ := bend A / 2 * (v ⬝ᵥ v) + drift r ξ ⬝ᵥ v

/-- `X` to one side at some acts of an episode and to the other at others, by `c`, in one direction, or not at all. -/
noncomputable def sway (A : Matrix (Fin L) (Fin L) ℝ) (c : Fin L → ℝ) (X : ℝ) (m : k → ℝ) (i : Option k) : Fin L → k → ℝ := fun l => shape A l • m + c l • side X i

variable {h0 : ∀ o, 0 ≤ r o} {h1 : ∑ o, r o = 1}

lemma chain_loss (hA : A.PosDef) (v : k → ℝ) (u : Fin L → k → ℝ) :
    summit A r ξ v - (chain A r ξ h0 h1).pay v u = 1 / 2 * ∑ j, (fun l => u l j - v j * shape A l) ⬝ᵥ A *ᵥ fun l => u l j - v j * shape A l := by
  have hs : A *ᵥ shape A = fun _ => 1 := (undo hA _).1
  have ek : (chain A r ξ h0 h1).keys u = ∑ l, u l + drift r ξ := by
    simp only [Body.keys, chain, sum_range, Fin.is_lt, dite_true, Fin.eta, sum_add_distrib, smul_add, ← sum_smul, h1, one_smul, drift]
  have e : ∀ j, (fun l => u l j - v j * shape A l) ⬝ᵥ A *ᵥ (fun l => u l j - v j * shape A l) = (fun l => u l j) ⬝ᵥ A *ᵥ (fun l => u l j) - 2 * (v j * ∑ l, u l j) + bend A * (v j * v j) := fun j => by
    have e1 : (fun l => u l j - v j * shape A l) = (fun l => u l j) - v j • shape A := by ext l; simp
    have e2 : (fun l => u l j) ⬝ᵥ A *ᵥ shape A = ∑ l, u l j := by rw [hs]; simp [dotProduct]
    have e3 : shape A ⬝ᵥ A *ᵥ (fun l => u l j) = ∑ l, u l j := by rw [form_swap hA.1, e2]
    have e4 : shape A ⬝ᵥ A *ᵥ shape A = bend A := by rw [hs, bend, dotProduct_comm]
    rw [e1]
    simp only [mulVec_sub, dotProduct_sub, sub_dotProduct, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, e2, e3, e4]; ring
  simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  rw [Body.pay, ek, summit, add_dotProduct]
  have e5 : (∑ l, u l) ⬝ᵥ v = ∑ j, v j * ∑ l, u l j := by
    simp only [dotProduct, Finset.sum_apply]; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  rw [e5]; simp only [chain, dotProduct]; ring

/-- What an episode's places tell across `c`: the best places say nothing there. -/
noncomputable def across (Y : ℝ) (ξ : O → Fin L → k → ℝ) (c : Fin L → ℝ) (u : Fin L → k → ℝ) (o : O) : Matrix k k ℝ :=
  (Y ^ 2)⁻¹ • vecMulVec (∑ l, c l • (u l + ξ o l)) (∑ l, c l • (u l + ξ o l))

/-- What the kicks tell there, whatever is done. -/
noncomputable def jolts (Y : ℝ) (r : O → ℝ) (ξ : O → Fin L → k → ℝ) (c : Fin L → ℝ) : Matrix k k ℝ := ∑ o, r o • (Y ^ 2)⁻¹ • vecMulVec (∑ l, c l • ξ o l) (∑ l, c l • ξ o l)

lemma across_sway (hc : c ⬝ᵥ shape A = 0) (hc1 : c ⬝ᵥ c = 1) (m : k → ℝ) (i : Option k) (o) : ∑ l, c l • (sway A c X m i l + ξ o l) = side X i + ∑ l, c l • ξ o l := by
  simp only [sway, smul_add, sum_add_distrib, smul_smul, ← sum_smul]
  have e1 : ∑ l, c l * shape A l = 0 := hc
  have e2 : ∑ l, c l * c l = 1 := hc1
  rw [e1, e2, zero_smul, one_smul, zero_add]

/-- By the price the best direction to stray in asks well for all of them, at any coverage. -/
lemma one_asks (hJ : J.Nonempty) (hp : 0 < p₀) (hf : 0 ≤ f) (hF : F.PosSemidef) {P : Matrix k k ℝ} (hP : P.PosDef) (h0 : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P *ᵥ y) (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ F *ᵥ y) {n : ℕ} (hn : n < N) :
    ∃ j, max (stays axes F 2 n P - comes J p₀ f N) 0 ^ 2 ≤ J.card ^ 2 * N * (2 * (Pi.single j 1 ⬝ᵥ price axes F 2 n P *ᵥ Pi.single j 1)) := by
  have hi := fun i => later_pos hP hF (by norm_num : (0 : ℝ) < 2) i
  set r : k → ℕ → ℝ := fun j i => (later F 2 i P)⁻¹ j j with hr
  have hrn : ∀ j i, 0 ≤ r j i := fun j i => by have := form_nonneg (hi i).inv (Pi.single j 1); simpa using this
  have h1 : stays axes F 2 n P = ∑ j ∈ J, ∑ i ∈ range n, r j i + ∑ j ∈ Jᶜ, ∑ i ∈ range n, r j i := by
    rw [sum_add_sum_compl, sum_comm]; exact Finset.sum_congr rfl fun i _ => axes_doubt _
  have h2 : ∑ j ∈ Jᶜ, ∑ i ∈ range n, r j i ≤ comes J p₀ f N := by
    rw [comes, ← nsmul_eq_mul]
    refine sum_le_card_nsmul _ _ _ fun j hj => ?_
    refine (sum_le_sum fun i _ => entry_le (hi i) (r := p₀ + i / 2 * f) (by positivity) j fun y => ?_).trans (sum_le_sum_of_subset_of_nonneg (range_mono hn.le) fun i _ _ => by positivity)
    have h7 : y j ^ 2 ≤ ∑ l ∈ Jᶜ, y l ^ 2 := single_le_sum (f := fun l => y l ^ 2) (fun l _ => sq_nonneg _) hj
    simp only [later, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
    have h8 := mul_le_mul_of_nonneg_left (sq_le_dot y j) hp.le
    have h9 : (i : ℝ) / 2 * (f * y j ^ 2) ≤ (i : ℝ) / 2 * (y ⬝ᵥ F *ᵥ y) := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left h7 hf).trans (hs y)) (by positivity)
    linarith [h0 y]
  obtain ⟨j, hj, hmax⟩ := exists_max_image J (fun j => ∑ i ∈ range n, r j i) hJ
  have h3 : ∑ j ∈ J, ∑ i ∈ range n, r j i ≤ J.card * ∑ i ∈ range n, r j i := by
    rw [← nsmul_eq_mul]; exact sum_le_card_nsmul _ _ _ hmax
  have h4 : (∑ i ∈ range n, r j i) ^ 2 ≤ n * ∑ i ∈ range n, r j i ^ 2 := by simpa using sum_mul_sq_le_sq_mul_sq (range n) (fun _ => (1 : ℝ)) (r j)
  have h5 : max (stays axes F 2 n P - comes J p₀ f N) 0 ≤ J.card * ∑ i ∈ range n, r j i := max_le (by linarith) (mul_nonneg (by positivity) (sum_nonneg fun i _ => hrn j i))
  have h6 := side_asks (F := F) (P := P) n j
  have r0 : 0 ≤ ∑ i ∈ range n, r j i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hnN : (n : ℝ) ≤ N := by exact_mod_cast hn.le
  refine ⟨j, ?_⟩
  calc _ ≤ (J.card * ∑ i ∈ range n, r j i) ^ 2 := pow_le_pow_left₀ (le_max_right _ _) h5 2
    _ ≤ J.card ^ 2 * (N * ∑ i ∈ range n, r j i ^ 2) := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left (h4.trans (mul_le_mul_of_nonneg_right hnN r0)) (by positivity)
    _ = J.card ^ 2 * N * ∑ i ∈ range n, r j i ^ 2 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (by positivity)

lemma bend_pos (hA : A.PosDef) (hL : 0 < L) : 0 < bend A := by
  have h := hA.inv.dotProduct_mulVec_pos (x := fun _ => (1 : ℝ)) (by intro hh; simpa using congrFun hh ⟨0, hL⟩)
  simpa [bend, shape] using h

/-- With two places or more an episode can sway across its best way. -/
lemma sways (hL : 2 ≤ L) (b : Fin L → ℝ) : ∃ c : Fin L → ℝ, c ⬝ᵥ b = 0 ∧ c ⬝ᵥ c = 1 := by
  set i₀ : Fin L := ⟨0, by omega⟩
  set i₁ : Fin L := ⟨1, by omega⟩
  have hne : i₀ ≠ i₁ := by simp [i₀, i₁]
  have key : ∀ x y : ℝ, x * b i₀ + y * b i₁ = 0 → x ^ 2 + y ^ 2 = 1 → ∃ c : Fin L → ℝ, c ⬝ᵥ b = 0 ∧ c ⬝ᵥ c = 1 := fun x y h1 h2 => by
    refine ⟨Pi.single i₀ x + Pi.single i₁ y, ?_, ?_⟩
    · simpa [add_dotProduct] using h1
    · simp [dotProduct_add, hne, hne.symm, ← sq, h2]
  by_cases h : b i₀ ^ 2 + b i₁ ^ 2 = 0
  · exact key 1 0 (by nlinarith [sq_nonneg (b i₀), sq_nonneg (b i₁)]) (by norm_num)
  · have hp : 0 < b i₀ ^ 2 + b i₁ ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm h)
    have hs := Real.sq_sqrt hp.le
    have s0 := (Real.sqrt_pos.2 hp).ne'
    refine key (b i₁ / √(b i₀ ^ 2 + b i₁ ^ 2)) (-b i₀ / √(b i₀ ^ 2 + b i₁ ^ 2)) (by ring) ?_
    rw [div_pow, div_pow, hs]; field_simp; ring

variable (M : Mind k H Y)

/-- **All that `Fits` asks is met by a chain of places**, for any cost of the walk and any kicks that are 0 in the mean. The ways looked at: the best by the mean, or that and a sway in one direction. `bend A`: how the best pay bends; `c · A c`: what a sway costs. -/
theorem chain_fits (hA : A.PosDef) (hY : 0 < Y) (hX : 0 < X) (hL : 0 < L) (hN : 0 < N) (hξ : ∀ l, ∑ o, r o • ξ o l = 0) (hc : c ⬝ᵥ shape A = 0) (hc1 : c ⬝ᵥ c = 1) (hJ : J.Nonempty) (hp : 0 < p₀) (hf : 0 ≤ f) (hP₀ : P₀.PosDef)
    (hp₀ : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P₀ *ᵥ y) (hw : ∀ o j (y : k → ℝ), 2 * X ^ 2 / Y ^ 2 * y j ^ 2 + 2 / Y ^ 2 * ((∑ l, c l • ξ o l) ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ P₀ *ᵥ y)
    (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ jolts Y r ξ c *ᵥ y) :
    Fits (chain A r ξ h0 h1) M (summit A r ξ) (fun l => √(bend A / 2) • axes l) (jolts Y r ξ c) P₀ 2 (across Y ξ c) (fun h => Set.range fun i => sway A c X (M.mean h) i) 0 1 (X ^ 2 * (c ⬝ᵥ A *ᵥ c) / 2)
      (bend A / 2 * comes J p₀ f N) (bend A * J.card ^ 2 * Y ^ 2 * N / X ^ 2) N := by
  have b0 := bend_pos hA hL
  have hY2 : 0 < (Y ^ 2)⁻¹ := by positivity
  have hη : 0 ≤ c ⬝ᵥ A *ᵥ c := form_nonneg hA c
  have rank : ∀ z : k → ℝ, (vecMulVec z z).PosSemidef := fun z => by simpa using posSemidef_vecMulVec_self_star z
  have mz : ∑ o, r o • ∑ l, c l • ξ o l = 0 := by
    simp only [smul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun l _ => ?_
    simp only [smul_comm (r _) (c l), ← smul_sum, hξ, smul_zero]
  have hF : (jolts Y r ξ c).PosSemidef := posSemidef_sum _ fun o _ => ((rank _).smul hY2.le).smul (h0 o)
  -- what a way on the menu shows
  have sh : ∀ m i, (chain A r ξ h0 h1).shows (across Y ξ c) (sway A c X m i) = jolts Y r ξ c + (Y ^ 2)⁻¹ • vecMulVec (side X i) (side X i) := fun m i => by
    have e1 : ∀ o, across Y ξ c (sway A c X m i) o = (Y ^ 2)⁻¹ • vecMulVec (side X i + ∑ l, c l • ξ o l) (side X i + ∑ l, c l • ξ o l) := fun o => by rw [across, across_sway hc hc1]
    simp only [Body.shows, chain, e1, jolts, vecMulVec_add, add_vecMulVec, smul_add, sum_add_distrib]
    have e2 : ∑ o, r o • (Y ^ 2)⁻¹ • vecMulVec (side X i) (∑ l, c l • ξ o l) = 0 := by
      have : (Y ^ 2)⁻¹ • vecMulVec (side X i) (∑ o, r o • ∑ l, c l • ξ o l) = 0 := by rw [mz]; simp
      rw [← this]
      ext x y; simp only [Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mul_sum]
      exact Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun l _ => by ring
    have e3 : ∑ o, r o • (Y ^ 2)⁻¹ • vecMulVec (∑ l, c l • ξ o l) (side X i) = 0 := by
      have : (Y ^ 2)⁻¹ • vecMulVec (∑ o, r o • ∑ l, c l • ξ o l) (side X i) = 0 := by rw [mz]; simp
      rw [← this]
      ext x y; simp only [Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mul_sum, sum_mul]
      exact Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun l _ => by ring
    rw [e2, e3, ← sum_smul, h1, one_smul]; abel
  have gap : ∀ m i, summit A r ξ m - (chain A r ξ h0 h1).pay m (sway A c X m i) = 1 / 2 * ((c ⬝ᵥ A *ᵥ c) * (side X i ⬝ᵥ side X i)) := fun m i => by
    have e : ∀ j, (fun l => sway A c X m i l j - m j * shape A l) = side X i j • c := fun j => by ext l; simp [sway]; ring
    rw [chain_loss hA]
    simp only [e, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    generalize c ⬝ᵥ A *ᵥ c = η
    simp only [dotProduct, mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  exact
  { hY := hY
    hτ := by norm_num
    hρ := le_rfl
    hε := le_rfl
    hS := mul_nonneg (by positivity) (mul_nonneg (by positivity) (sum_nonneg fun i _ => by positivity))
    hK := by have := hJ.card_pos; positivity
    hP₀ := hP₀
    mtop := ((meas_dot measurable_id measurable_id).const_mul _).add (meas_dot measurable_const measurable_id)
    up := fun v u => by
      have := chain_loss (r := r) (ξ := ξ) (h0 := h0) (h1 := h1) hA v u
      have h : 0 ≤ ∑ j, (fun l => u l j - v j * shape A l) ⬝ᵥ A *ᵥ fun l => u l j - v j * shape A l := sum_nonneg fun j _ => form_nonneg hA _
      linarith
    best := fun h => by
      refine ⟨_, ⟨none, rfl⟩, ?_, fun v => ?_, ?_⟩
      · have := gap (M.mean h) none
        simp only [side, dotProduct_zero, mul_zero] at this; beta_reduce; linarith
      · have := chain_loss (r := r) (ξ := ξ) (h0 := h0) (h1 := h1) hA v (sway A c X (M.mean h) none)
        have e : ∀ j, (fun l => sway A c X (M.mean h) none l j - v j * shape A l) = (M.mean h j - v j) • shape A := fun j => by ext l; simp [sway, side]; ring
        have e4 : shape A ⬝ᵥ A *ᵥ shape A = bend A := by rw [show A *ᵥ shape A = fun _ => 1 from (undo hA _).1, bend, dotProduct_comm]
        simp only [e, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, e4] at this
        have e5 : 1 / 2 * ∑ l, ((√(bend A / 2) • axes l) ⬝ᵥ (v - M.mean h)) ^ 2 = bend A / 2 * ∑ j, (v j - M.mean h j) ^ 2 := by
          rw [← axes_bend]; simp only [smul_dotProduct, smul_eq_mul, mul_pow, Real.sq_sqrt (by positivity : 0 ≤ bend A / 2), ← mul_sum]; ring
        have e6 : 1 / 2 * ∑ j, (M.mean h j - v j) * ((M.mean h j - v j) * bend A) = bend A / 2 * ∑ j, (v j - M.mean h j) ^ 2 := by
          rw [mul_sum, mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
        beta_reduce
        rw [e5]; rw [e6] at this; linarith
      · intro y; beta_reduce; rw [sh]; simp [side]
    hF := hF
    hT := fun u o => (rank _).smul hY2.le
    counted := fun h u _ o y => by
      have e : (chain A r ξ h0 h1).told Y L u o = ∑ l : Fin L, (Y ^ 2)⁻¹ • vecMulVec (u l + ξ o l) (u l + ξ o l) := by
        simp only [Body.told, chain, sum_range, Fin.is_lt, dite_true, Fin.eta]
      rw [e, across, sum_mulVec, dotProduct_sum]
      simp only [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, ← mul_sum]
      refine mul_le_mul_of_nonneg_left ?_ hY2.le
      simp only [sum_dotProduct, smul_dotProduct, smul_eq_mul]
      have h2 := sum_mul_sq_le_sq_mul_sq univ c fun l => (u l + ξ o l) ⬝ᵥ y
      have h3 : ∑ l, c l ^ 2 = 1 := by rw [← hc1, dotProduct]; exact Finset.sum_congr rfl fun _ _ => sq _
      rwa [h3, one_mul] at h2
    warm := fun h u hu o y => by
      obtain ⟨i, rfl⟩ := hu
      beta_reduce
      rw [across, across_sway hc hc1, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, add_dotProduct]
      have h2 : ∀ a b : ℝ, (Y ^ 2)⁻¹ * (a + b) ^ 2 ≤ 2 / Y ^ 2 * a ^ 2 + 2 / Y ^ 2 * b ^ 2 := fun a b => by
        have e : 2 / Y ^ 2 * a ^ 2 + 2 / Y ^ 2 * b ^ 2 = (Y ^ 2)⁻¹ * (2 * (a ^ 2 + b ^ 2)) := by field_simp
        rw [e]; exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (a - b)]) hY2.le
      refine (h2 _ _).trans ?_
      cases i with
      | none =>
        obtain ⟨j, -⟩ := id hJ
        have h3 := hw o j y
        have h4 : 0 ≤ 2 * X ^ 2 / Y ^ 2 * y j ^ 2 := by positivity
        simp only [side, zero_dotProduct]; linarith
      | some j =>
        have h3 := hw o j y
        have e : 2 / Y ^ 2 * (X * y j) ^ 2 = 2 * X ^ 2 / Y ^ 2 * y j ^ 2 := by ring
        rw [side_dot, e]; linarith
    near := fun h u hu => by
      obtain ⟨i, rfl⟩ := hu
      beta_reduce; rw [gap]
      cases i with
      | none => simp [side]; positivity
      | some j => rw [side_dot]; simp [side]; linarith
    asks := fun h hh n hn => by
      obtain ⟨j, hj⟩ := one_asks (F := jolts Y r ξ c) hJ hp hf hF (M.pos h).inv (fun y => (hp₀ y).trans (hh y)) hs hn
      refine ⟨_, ⟨some j, rfl⟩, ?_⟩
      set P := (M.C h)⁻¹ with hP
      have s0 : 0 ≤ bend A / 2 := by positivity
      have h8 := asks_nonneg (g := axes) (F := jolts Y r ξ c) (P := P) (by norm_num : (0 : ℝ) < 2) hF n
      beta_reduce
      have e1 : stays (fun l => √(bend A / 2) • axes l) (jolts Y r ξ c) 2 n P = bend A / 2 * stays axes (jolts Y r ξ c) 2 n P := by simp only [stays, doubt_scaled s0, mul_sum]
      have e2 : side X (some j) = X • Pi.single j (1 : ℝ) := by
        ext l; simp only [side, Pi.smul_apply, Pi.single_apply, smul_eq_mul]; split_ifs <;> ring
      have e3 : ∀ a b : ℝ, max (bend A / 2 * a - bend A / 2 * b) 0 = bend A / 2 * max (a - b) 0 := fun a b => by rw [mul_max_of_nonneg _ _ s0, mul_zero, mul_sub]
      rw [e1, e3, price_scaled s0, sh, smul_mul_assoc, trace_smul, mul_add, trace_add, Matrix.mul_smul, trace_smul, price_key, e2]
      simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
      set g := Pi.single j 1 ⬝ᵥ price axes (jolts Y r ξ c) 2 n P *ᵥ Pi.single j 1
      have h9 : 0 ≤ bend A * J.card ^ 2 * Y ^ 2 * N / X ^ 2 * (bend A / 2 * (price axes (jolts Y r ξ c) 2 n P * jolts Y r ξ c).trace) := by positivity
      calc _ = (bend A / 2) ^ 2 * max (stays axes (jolts Y r ξ c) 2 n P - comes J p₀ f N) 0 ^ 2 := by ring
        _ ≤ (bend A / 2) ^ 2 * (J.card ^ 2 * N * (2 * g)) := mul_le_mul_of_nonneg_left hj (sq_nonneg _)
        _ = bend A * J.card ^ 2 * Y ^ 2 * N / X ^ 2 * (bend A / 2 * ((Y ^ 2)⁻¹ * (X * (X * g)))) := by field_simp
        _ ≤ _ := by linarith }

/-- **What the priced agent loses there**, `k = |J|` directions not shown by the kicks: `√8 · √(bend · cost of a sway) · k Y √N`, what the shown ones cost, and `2 X²` times the cost of a sway. The number of places comes in only through `bend` and that cost. -/
theorem chain_loses (hA : A.PosDef) (hY : 0 < Y) (hX : 0 < X) (hL : 0 < L) (hN : 0 < N) (hξ : ∀ l, ∑ o, r o • ξ o l = 0) (hc : c ⬝ᵥ shape A = 0) (hc1 : c ⬝ᵥ c = 1) (hJ : J.Nonempty) (hp : 0 < p₀) (hf : 0 ≤ f) (hP₀ : P₀.PosDef)
    (hp₀ : ∀ y : k → ℝ, p₀ * (y ⬝ᵥ y) ≤ y ⬝ᵥ P₀ *ᵥ y) (hw : ∀ o j (y : k → ℝ), 2 * X ^ 2 / Y ^ 2 * y j ^ 2 + 2 / Y ^ 2 * ((∑ l, c l • ξ o l) ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ P₀ *ᵥ y)
    (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ jolts Y r ξ c *ᵥ y) (ht : bend A / 2 * ∑ j, P₀⁻¹ j j ≤ X ^ 2 * (c ⬝ᵥ A *ᵥ c)) :
    ∃ σ : ℕ → H → Fin L → k → ℝ, (∀ n, Measurable (σ n)) ∧ ∀ h, Under P₀ (M.C h)⁻¹ →
      ∫⁻ w, M.bel h w * (chain A r ξ h0 h1).lose M (summit A r ξ) σ N w h ≤ ENNReal.ofReal (√8 * √(bend A * (c ⬝ᵥ A *ᵥ c)) * (J.card * Y * √N) + 2 * X ^ 2 * (c ⬝ᵥ A *ᵥ c) + bend A / 2 * comes J p₀ f N) := by
  have b0 := bend_pos hA hL
  have hη : 0 < c ⬝ᵥ A *ᵥ c := by simpa using hA.dotProduct_mulVec_pos (x := c) (by rintro rfl; simp at hc1)
  have ms : ∀ i : Option k, Measurable fun h => sway A c X (M.mean h) i := fun i => Measurable.of_eval fun l => (M.mmean.const_smul (shape A l)).add_const _
  have mT : ∀ o, Measurable fun u => across Y ξ c u o := fun o => meas_matrix fun i j => by
    simp only [across, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, Finset.sum_apply, Pi.smul_apply, Pi.add_apply]
    have h2 : ∀ i, Measurable fun u : Fin L → k → ℝ => ∑ l, c l * (u l i + ξ o l i) := fun i => Finset.measurable_sum _ fun l _ => (Measurable.add_const (by fun_prop) _).const_mul _
    exact ((h2 i).mul (h2 j)).const_mul _
  obtain ⟨g1, g2⟩ := agent_ok (chain A r ξ h0 h1) M (fun l => √(bend A / 2) • axes l) (jolts Y r ξ c) 2 (across Y ξ c) (fun i h => sway A c X (M.mean h) i) ms mT
  refine ⟨_, g1, fun h hh => ?_⟩
  refine (priced_root (chain_fits (h0 := h0) (h1 := h1) M hA hY hX hL hN hξ hc hc1 hJ hp hf hP₀ hp₀ hw hs) g1 g2 (c₀ := X ^ 2 * (c ⬝ᵥ A *ᵥ c)) (by rw [doubt_scaled (by positivity), axes_doubt]; exact ht) (by positivity) hh).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  have e : bend A * J.card ^ 2 * Y ^ 2 * N / X ^ 2 * (2 * (X ^ 2 * (c ⬝ᵥ A *ᵥ c) / 2) + X ^ 2 * (c ⬝ᵥ A *ᵥ c)) = (J.card * Y) ^ 2 * (2 * (bend A * (c ⬝ᵥ A *ᵥ c)) * N) := by field_simp; ring
  have e8 : √(8 : ℝ) = 2 * √2 := by rw [show (8 : ℝ) = 2 ^ 2 * 2 by norm_num, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  rw [e, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_mul (by norm_num), e8]; ring
/-- **Nothing left to demand but two places and a warm start**: no kicks, a start as wide in every direction as `p² ≥ d · bend / (Y² η)` lets it, `η = c · A c` the cost of a sway of 1. Then the priced agent is there, and loses `√8 √(bend η) · d Y √N + p Y² η`. The sway is `X² = p Y² / 2`. -/
theorem chain_plain [Nonempty k] (hA : A.PosDef) (hY : 0 < Y) (hL : 0 < L) (hN : 0 < N) (hc : c ⬝ᵥ shape A = 0) (hc1 : c ⬝ᵥ c = 1) {p : ℝ} (hp : 0 < p) (hpw : Fintype.card k * bend A ≤ p ^ 2 * (Y ^ 2 * (c ⬝ᵥ A *ᵥ c))) :
    ∃ σ : ℕ → H → Fin L → k → ℝ, (∀ n, Measurable (σ n)) ∧ ∀ h, (M.C h)⁻¹ = p • 1 →
      ∫⁻ w, M.bel h w * (chain A (fun _ : Unit => 1) (fun _ _ => 0) (fun _ => zero_le_one) (by simp)).lose M (summit A (fun _ : Unit => 1) fun _ _ => 0) σ N w h ≤
        ENNReal.ofReal (√8 * √(bend A * (c ⬝ᵥ A *ᵥ c)) * (Fintype.card k * Y * √N) + p * Y ^ 2 * (c ⬝ᵥ A *ᵥ c)) := by
  have hX : 0 < √(p * Y ^ 2 / 2) := Real.sqrt_pos.2 (by positivity)
  have sX : √(p * Y ^ 2 / 2) ^ 2 = p * Y ^ 2 / 2 := Real.sq_sqrt (by positivity)
  have form : ∀ y : k → ℝ, y ⬝ᵥ (p • (1 : Matrix k k ℝ)) *ᵥ y = p * (y ⬝ᵥ y) := fun y => by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have inv : (p • (1 : Matrix k k ℝ))⁻¹ = p⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hp.ne', one_smul])
  obtain ⟨σ, h1, h2⟩ := chain_loses (N := N) (f := 0) (p₀ := p) (P₀ := p • 1) (J := univ) (r := fun _ : Unit => (1 : ℝ)) (ξ := fun _ _ => 0) (h0 := fun _ => zero_le_one) (h1 := by simp) M hA hY hX hL hN (by simp) hc hc1 univ_nonempty hp le_rfl (PosDef.one.smul hp)
    (fun y => (form y).ge) (fun o j y => by
      rw [form, sX, show 2 * (p * Y ^ 2 / 2) / Y ^ 2 = p by field_simp]
      simpa using mul_le_mul_of_nonneg_left (sq_le_dot y j) hp.le) (by simp [jolts]) (by
      rw [inv, sX]
      simp only [Matrix.smul_apply, one_apply_eq, smul_eq_mul, mul_one, sum_const, card_univ, nsmul_eq_mul]
      have e : bend A / 2 * (Fintype.card k * p⁻¹) = Fintype.card k * bend A / (2 * p) := by field_simp
      rw [e, div_le_iff₀ (by positivity)]
      nlinarith)
  refine ⟨σ, h1, fun h hh => (h2 h (by rw [hh]; exact fun _ => le_rfl)).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))⟩
  rw [sX, show comes (univ : Finset k) p 0 N = 0 by simp [comes], card_univ]; ring

end Chain
end Checks
end PricedEpisodes
end Bamdp

#print axioms Bamdp.PricedEpisodes.Checks.k_of_d_four
#print axioms Bamdp.PricedEpisodes.Checks.comes_log
#print axioms Bamdp.PricedEpisodes.Checks.comes_flat
#print axioms Bamdp.PricedEpisodes.Checks.same_choice
#print axioms Bamdp.PricedEpisodes.Checks.free_runs_off
#print axioms Bamdp.PricedEpisodes.Checks.even_price
#print axioms Bamdp.PricedEpisodes.Checks.kicked
#print axioms Bamdp.PricedEpisodes.Checks.takes
#print axioms Bamdp.PricedEpisodes.Checks.steady
#print axioms Bamdp.PricedEpisodes.Checks.hasty_truly
#print axioms Bamdp.PricedEpisodes.Checks.early_truly
#print axioms Bamdp.PricedEpisodes.Checks.posts_agent
#print axioms Bamdp.PricedEpisodes.Checks.chain_loss
#print axioms Bamdp.PricedEpisodes.Checks.one_asks
#print axioms Bamdp.PricedEpisodes.Checks.walk_form
#print axioms Bamdp.PricedEpisodes.Checks.sways
#print axioms Bamdp.PricedEpisodes.Checks.chain_fits
#print axioms Bamdp.PricedEpisodes.Checks.chain_loses
#print axioms Bamdp.PricedEpisodes.Checks.chain_plain
