import BamdpAnyBody
import BamdpOwnCritic

/-!
# `BamdpAnyBody`, read by another

**1. One ask can't be mended** (`no_weight`, `no_share`, `halts`). In the stay-or-go body an agent plans `D` episodes at the most. It counts what isn't known at the end as often as it likes, up to `W` times, and may take any way within `E` times `cert` of the least. It loses at least `c N / ((D + 1) log W)`. So the exact least, ties and the weight `m + 1` aren't what `short_sight` hangs on: with the weight `a (m + 1)` and a miss of one part in `(m + 1) / e` it is still `N / log N`. A miss of a fixed share of the whole least isn't covered: that lets an agent go wherever its mean is within about `√(2 log m)` widths.

**2. Agents that draw** (`no_agent_drawn`): the floor `log² N` holds for them, told `N` or not.

**3. For the order the rule of hope is not enough** (`uneven`). One way costs all of a number, the other half of it, and every episode tells the number alike. The best order is `log N`, and the rule of hope loses at least `c log² N` (`hope_loses`), since it takes the dear way for its wider pay. Any agent that takes the least of what it loses now and what comes after, whatever it says comes after, loses at most `C (1 + log N)` (`least_right`), for the second is the same for either way. The agent by its own critic is one (`own_right`).

What is not shown: that its own critic reaches the best order in every body. `own_near` has a log over it.
-/

set_option linter.unusedSectionVars false

open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLine
namespace UntilWrongAnyBody
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone AnyBody
open ProbabilityTheory (gaussianReal gaussianPDFReal gaussianPDF)

section Missing
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool}

/-- **Where it stops for good, if it may miss.** An agent that takes the least of a line with `X` uses at its end, or comes within `E` times what isn't known, stays at every record with a sum low enough. -/
lemma halts (hY : 0 < Y) {d X : ℕ} {E R l : ℝ} (hE : 0 ≤ E) (hR : 0 < R) (hl1 : ((d + 1 : ℕ) : ℝ) * (Y ^ 2)⁻¹ * l ≤ R ^ 2) (hl2 : ((d + X : ℕ) : ℝ) * Real.exp (-(l / 2)) < l / 2)
    {h : H} {a : Bool} (hl : line dare M better d X h a ≤ ahead dare M better (d + 1) X h + ENNReal.ofReal E * cert dare M better h) (hp' : 2 * E * √(held M h) ≤ R) (hs : tally M h ≤ -R) : a = false := by
  by_contra ha
  have ha : a = true := by simpa using ha
  set q := (Y ^ 2)⁻¹ with hq
  have q0 : 0 < q := by positivity
  set p := held M h with hp
  have p0 : 0 < p := held_pos h
  set s := tally M h with hs'
  set μ := M.mean h () with hμ
  have eμ : μ = s / p := mean_is h
  have μ0 : μ < 0 := by rw [eμ]; exact div_neg_of_neg_of_pos (by linarith) p0
  set j : ℝ := ((d + 1 : ℕ) : ℝ) with hj
  have j0 : 0 < j := by positivity
  set σ := 1 / p - 1 / (p + j * q) with hσ
  have eσ : σ = j * q / (p * (p + j * q)) := by rw [hσ]; field_simp; ring
  have σ0 : 0 < σ := by rw [eσ]; positivity
  set θ := -μ / σ with hθ
  have θ0 : 0 < θ := div_pos (by linarith) σ0
  set K : ℕ := d + X with hK
  rw [ha] at hl
  have r0 : 0 < √p := Real.sqrt_pos.2 p0
  have wc : ENNReal.ofReal E * cert dare M better h ≤ ENNReal.ofReal (E / √p) := by
    rw [div_eq_mul_one_div, ENNReal.ofReal_mul hE]; exact mul_le_mul_right (cert_width hY h) _
  have h2 : line dare M better d X h true ≤ line dare M better d X h false + ENNReal.ofReal (E / √p) := hl.trans (add_le_add (iInf_le _ false) wc)
  set A := lacks dare M better h false with hA
  have At : A ≠ ⊤ := lacks_finite hY dare_best h false
  have h3 : line dare M better d X h false ≤ A + K * A := by
    rw [line, next_stay M hY fun h' k => (ahead_flat d _ h h' k).symm]
    refine add_le_add le_rfl ?_
    have := ahead_far (B := dare) (M := M) hY better_meas 0 d (X := (X : ℝ≥0∞)) (ENNReal.natCast_ne_top _) h
    rw [Nat.zero_add, ahead] at this
    refine this.trans ?_
    rw [hK]; push_cast
    rw [add_comm (X : ℝ≥0∞)]
    exact mul_le_mul_right (iInf_le _ false) _
  have h4 : lacks dare M better h true = A + ENNReal.ofReal (-μ) := by
    have b0 : better (M.mean h) = 0 := by rw [better, max_eq_left]; exact μ0.le
    rw [hA, lacks_stay hY, b0, lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h true, b0, dare_pay]
    simp [hμ]
  have mA : Measurable (ahead dare M better d X) := ahead_meas better_meas ((cert_meas_of better_meas).const_mul _) _
  have h5 : K * A ≤ next dare M (ahead dare M better d X) h true + K * worth (Y ^ 2)⁻¹ θ (d + 1) s p := by
    calc _ = next dare M (fun h => (K : ℝ≥0∞) * lacks dare M better h false) h true := by rw [next_mul dare M (ENNReal.natCast_ne_top _), lacks_next hY better_meas]
      _ ≤ next dare M (fun h => ahead dare M better d X h + K * worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) h true := next_mono dare M (deep hY θ0 X d) h true
      _ = _ := by rw [next_add dare M mA, next_mul dare M (ENNReal.natCast_ne_top _), worth_go hY θ0]
  have h6 : (A + K * A) + ENNReal.ofReal (-μ) ≤ (A + K * A) + (K * worth (Y ^ 2)⁻¹ θ (d + 1) s p + ENNReal.ofReal (E / √p)) := by
    calc _ = lacks dare M better h true + K * A := by rw [h4]; ring
      _ ≤ lacks dare M better h true + (next dare M (ahead dare M better d X) h true + K * worth (Y ^ 2)⁻¹ θ (d + 1) s p) := add_le_add le_rfl h5
      _ = line dare M better d X h true + K * worth (Y ^ 2)⁻¹ θ (d + 1) s p := by rw [line, add_assoc]
      _ ≤ (A + K * A + ENNReal.ofReal (E / √p)) + K * worth (Y ^ 2)⁻¹ θ (d + 1) s p := add_le_add (h2.trans (add_le_add h3 le_rfl)) le_rfl
      _ = _ := by ring
  have h7 := (ENNReal.add_le_add_iff_left (ENNReal.add_ne_top.2 ⟨At, ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) At⟩)).1 h6
  have e8 : worth (Y ^ 2)⁻¹ θ (d + 1) s p = ENNReal.ofReal (σ / -μ * Real.exp (-(μ ^ 2 / σ / 2))) := by
    rw [worth, ← hq, ← hj, ← hσ, ← eμ]
    congr 2
    · rw [hθ, one_div_div]
    · rw [hθ]; congr 1; field_simp; ring
  have m0 : 0 < -μ := by linarith
  rw [e8, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_le_ofReal_iff (by positivity)] at h7
  set x := μ ^ 2 / σ with hx
  have x1 : l ≤ x := by
    have e : x = s ^ 2 * (p + j * q) / (p * (j * q)) := by rw [hx, eσ, eμ]; field_simp
    rw [e, le_div_iff₀ (by positivity)]
    have : R ^ 2 ≤ s ^ 2 := by nlinarith
    have h8 : j * q * l ≤ s ^ 2 := hl1.trans this
    nlinarith [mul_le_mul_of_nonneg_left h8 p0.le, mul_nonneg (sq_nonneg s) (mul_pos j0 q0).le]
  -- the miss is half of what going costs, at the most
  have half : E / √p ≤ -μ / 2 := by
    have e : -μ = -s / p := by rw [eμ]; ring
    rw [e, div_div, div_le_div_iff₀ r0 (by positivity)]
    have h8 : 2 * E * √p ≤ -s := hp'.trans (by linarith)
    calc E * (p * 2) = (2 * E * √p) * √p := by nlinarith [Real.mul_self_sqrt p0.le]
      _ ≤ _ := mul_le_mul_of_nonneg_right h8 r0.le
  have h9 : x / 2 ≤ K * Real.exp (-(x / 2)) := by
    have h8 : -μ / 2 ≤ K * (σ / -μ * Real.exp (-(x / 2))) := by linarith
    have : -μ / 2 * (-μ) / σ ≤ K * Real.exp (-(x / 2)) := by
      rw [div_le_iff₀ σ0]
      calc _ ≤ (K * (σ / -μ * Real.exp (-(x / 2)))) * -μ := mul_le_mul_of_nonneg_right h8 m0.le
        _ = _ := by have m1 : μ ≠ 0 := μ0.ne
                    field_simp
    rw [hx]; refine le_trans (le_of_eq ?_) this; ring
  have h10 : (K : ℝ) * Real.exp (-(x / 2)) ≤ K * Real.exp (-(l / 2)) := by gcongr
  linarith

/-- **So it loses**, if it stops at the records where no more than `P` is known, and its first `i` goes leave it there. -/
lemma halted (hY : 0 < Y) (N : ℕ) {R P : ℝ} (hf : ∀ m < N, ∀ h, held M h ≤ P → tally M h ≤ -R → act m h = false) (n) : ∀ i m : ℕ, m + n ≤ N → ∀ h, held M h + i * (Y ^ 2)⁻¹ ≤ P →
    ((n - i : ℕ) : ℝ≥0∞) * mean M (fun w h => ENNReal.ofReal (w ()) * low Y R i (w ()) (tally M h)) h ≤ lost dare M better act n m h := by
  have mF := pays_low_meas M R
  have stay_is : ∀ h, lacks dare M better h false = ∫⁻ w, M.bel h w * ENNReal.ofReal (w ()) := fun h => lintegral_congr fun w => by
    congr 1; simp only [dare_pay, better]; simp [ENNReal.ofReal_max]
  induction n with
  | zero => intro i m _ h _; simp
  | succ n ih =>
    intro i m hm h hP
    set F := fun i (w : Unit → ℝ) h => ENNReal.ofReal (w ()) * low Y R i (w ()) (tally M h) with hF
    have le_stay : ∀ i, mean M (F i) h ≤ lacks dare M better h false := fun i => by
      rw [stay_is]; exact lintegral_mono fun w => mul_le_mul_right (mul_le_of_le_one_right zero_le (low_le _ _ _ _)) _
    rw [lost]
    cases ha : act m h
    · have h1 : ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h ≤ next dare M (lost dare M better act n (m + 1)) h false := by
        rw [← next_stay M hY (f := fun h => ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h) (h := h) (c := ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h) fun h' s => by simp only [mean, hF, s.bel M, same_tally s]]
        refine next_goes dare M fun o h' g => ih i (m + 1) (by omega) h' ?_
        obtain ⟨y, rfl⟩ := g
        rwa [← same_held (stay M h y)]
      · calc _ ≤ ((1 + (n - i) : ℕ) : ℝ≥0∞) * mean M (F i) h := by gcongr; omega
          _ = mean M (F i) h + ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h := by push_cast; ring
          _ ≤ _ := add_le_add (le_stay i) h1
    · cases i with
      | zero =>
        have : ¬ tally M h ≤ -R := fun hs => by rw [hf m (by omega) h (by simpa using hP) hs] at ha; exact Bool.false_ne_true ha
        have e : mean M (F 0) h = 0 := by
          have : ∀ w : Unit → ℝ, F 0 w h = 0 := fun w => by
            simp only [hF, low_nought R _ _ this, mul_zero]
          simp only [mean, this, mul_zero, lintegral_zero]
        rw [e, mul_zero]; exact zero_le
      | succ i =>
        have e1 : mean M (F (i + 1)) h = next dare M (mean M (F i)) h true := by
          rw [next_mean dare M hY (mF i), after_go]
          refine lintegral_congr fun w => ?_
          have : dare.tell M (F i) true () 1 w h = ENNReal.ofReal (w ()) * dare.tell M (fun w h => low Y R i (w ()) (tally M h)) true () 1 w h := by
            simp only [Body.tell, hF, mul_left_comm _ (ENNReal.ofReal (w ()))]
            exact lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
          rw [this, low_go hY]
        rw [show n + 1 - (i + 1) = n - i by omega, e1, ← next_mul dare M (ENNReal.natCast_ne_top _)]
        refine (next_goes dare M fun o h' g => ih i (m + 1) (by omega) h' ?_).trans le_add_self
        obtain ⟨y, rfl⟩ := g
        have ez : dare.key 0 true o = fun _ => 1 := by funext _; simp [dare]
        change held M (M.nx h (dare.key 0 true o) y) + _ ≤ _
        rw [ez, held_go hY]
        push_cast at hP; linarith

/-- The share of lives that stop for good, at the least, where it takes a `G`th of the answers. -/
noncomputable def part (G : ℝ) : ℝ := (√(4 * Real.pi))⁻¹ * Real.exp (-(25 * G / 2))

lemma part_pos (G : ℝ) : 0 < part G := by unfold part; positivity

lemma low_part {R v s G : ℝ} {i : ℕ} (hG : 1 ≤ G) (hR : 0 < R) (hs : |s| ≤ R) (v0 : 0 ≤ v) (hv : v * R ≤ 1) (i1 : R ^ 2 ≤ G * (i * (Y ^ 2)⁻¹)) (i2 : G * (i * (Y ^ 2)⁻¹) ≤ 2 * R ^ 2) : ENNReal.ofReal (part G) ≤ low Y R i v s := by
  set V := i * (Y ^ 2)⁻¹ with hV
  have G0 : 0 < G := by linarith
  have R2 : 0 < R ^ 2 := by positivity
  have V0 : 0 < V := by by_contra hn; push Not at hn; nlinarith
  have V2 : V ≤ 2 * R ^ 2 := by nlinarith
  obtain ⟨s1, s2⟩ := abs_le.1 hs
  have a1 : i * (v * (Y ^ 2)⁻¹) = v * V := by rw [hV]; ring
  have a2 : v * V ≤ 2 * R := by
    calc _ ≤ v * (2 * R ^ 2) := by gcongr
      _ = (v * R) * (2 * R) := by ring
      _ ≤ 1 * (2 * R) := by gcongr
      _ = _ := one_mul _
  have a3 : 0 ≤ v * V := by positivity
  have h1 := piece (a := s + v * V) (x := -2 * R) (b := R) (r := 25 * R ^ 2) V0 hR.le fun t ht => by
    obtain ⟨t1, t2⟩ := ht
    rw [show 25 * R ^ 2 = (5 * R) ^ 2 by ring]
    exact sq_le_sq' (by linarith) (by linarith)
  rw [low_eq, a1]
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (h1.trans (measure_mono fun t ht => by have := ht.2; simp only [Set.mem_Iic]; linarith))
  have e1 : √(4 * Real.pi * R ^ 2) = √(4 * Real.pi) * R := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hR.le]
  have h2 : √(2 * Real.pi * V) ≤ √(4 * Real.pi) * R := by
    rw [← e1]; refine Real.sqrt_le_sqrt ?_
    nlinarith [Real.pi_pos]
  have h3 : 25 * R ^ 2 / (2 * V) ≤ 25 * G / 2 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
  calc part G = R * ((√(4 * Real.pi) * R)⁻¹ * Real.exp (-(25 * G / 2))) := by rw [part]; field_simp
    _ ≤ _ := by gcongr

lemma room {E R b p V : ℝ} (hE : 0 ≤ E) (hR : 0 ≤ R) (hb : 0 ≤ b) (hV : 0 ≤ V) (h : b ≤ p + V) (h1 : (16 * E ^ 2 + 1) * V ≤ 2 * R ^ 2) (h2 : 8 * E ^ 2 * p ≤ R ^ 2) : 2 * E * √b ≤ R := by
  refine (sq_le_sq₀ (by positivity) hR).1 ?_
  rw [mul_pow, Real.sq_sqrt hb]
  have h5 : (2 * E) ^ 2 * b ≤ (2 * E) ^ 2 * (p + V) := by gcongr
  nlinarith

/-- The good worlds near nought, times the chance to stop for good in them. -/
lemma gains_part (hY : 0 < Y) (h : H) {R G : ℝ} {i : ℕ} (hG : 1 ≤ G) (hR : 0 < R) (hs : |tally M h| ≤ R) (r1 : 1 / R ≤ Y) (i1 : R ^ 2 ≤ G * (i * (Y ^ 2)⁻¹)) (i2 : G * (i * (Y ^ 2)⁻¹) ≤ 2 * R ^ 2) :
    ENNReal.ofReal (dense M h * ((1 / R) ^ 2 / 2)) * ENNReal.ofReal (part G) ≤ mean M (fun w h => ENNReal.ofReal (w ()) * low Y R i (w ()) (tally M h)) h := by
  refine (mul_le_mul_left (small_gains hY h (by positivity) r1) _).trans ?_
  rw [← lintegral_mul_const' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun w => ?_
  rw [mul_assoc]
  refine mul_le_mul_right ?_ _
  by_cases hw : w () ∈ Set.Ioc 0 (1 / R)
  · rw [Set.indicator_of_mem hw]
    exact mul_le_mul_right (low_part hG hR hs hw.1.le (by have := hw.2; rwa [le_div_iff₀ hR] at this) i1 i2) _
  · rw [Set.indicator_of_notMem hw, zero_mul]; exact zero_le

/-- **No weight on what comes after, and no room to miss, mends a plan of `D` episodes.** In the stay-or-go body, from any belief and with any noise: an agent plans `δ m ≤ D` episodes ahead and counts what isn't known at the end `X m` times, `X m` whatever it likes with `δ m + X m ≤ W`; and it may take any way within `E` times what isn't known (now) of the least. It loses at least a number times `N / ((D + 1) log W)`. The number hangs on `E`, the noise and the belief at the start only. -/
theorem no_weight (hY : 0 < Y) (h : H) {E : ℝ} (hE : 0 ≤ E) : ∃ c > 0, ∃ K > 0, ∀ (D N W : ℕ) (δ X : ℕ → ℕ) (act : ℕ → H → Bool), 2 ≤ W → K * ((D + 1 : ℕ) * Real.log W) ≤ N → (∀ m < N, δ m ≤ D) → (∀ m < N, δ m + X m ≤ W) →
    (∀ m < N, ∀ h, line dare M better (δ m) (X m) h (act m h) ≤ ahead dare M better (δ m + 1) (X m) h + ENNReal.ofReal E * cert dare M better h) →
    ENNReal.ofReal (c * (N / ((D + 1 : ℕ) * Real.log W))) ≤ lost dare M better act N 0 h := by
  set q := (Y ^ 2)⁻¹ with hq
  have q0 : 0 < q := by positivity
  set s := tally M h with hs
  set p := held M h with hp
  have p0 : 0 < p := held_pos h
  have b0 := dense_pos (M := M) h
  set G := 16 * E ^ 2 + 1 with hG
  have G1 : 1 ≤ G := by rw [hG]; nlinarith [sq_nonneg E]
  have G0 : 0 < G := by linarith
  have c0 := part_pos G
  set T := G * q + s ^ 2 + 8 * E ^ 2 * p with hT
  have T0 : 0 < T := by positivity
  refine ⟨dense M h * part G / (16 * T), by positivity, 16 * T / (G * q), by positivity, fun D N W δ X act hW2 hK hD hX hl => ?_⟩
  have W2 : (2 : ℝ) ≤ W := by exact_mod_cast hW2
  have W0 : (0 : ℝ) < W := by linarith
  have l0 : 1 / 2 ≤ Real.log W := by
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 2 by norm_num)
    have h2 := Real.log_le_log (by norm_num) W2
    norm_num at h1; linarith
  set l := Real.log W with hl'
  have lp : 0 < l := by linarith
  set F : ℝ := ((D + 1 : ℕ) : ℝ) with hF
  have F1 : 1 ≤ F := by rw [hF]; exact_mod_cast Nat.le_add_left 1 D
  have F0 : 0 < F := by linarith
  set R := √(F * T * (4 * l)) with hR
  have R2 : R ^ 2 = F * T * (4 * l) := Real.sq_sqrt (by positivity)
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have big : T ≤ R ^ 2 := by
    rw [R2]
    have : 1 ≤ F * (4 * l) := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this T0.le]
  have pE : 0 ≤ 8 * E ^ 2 * p := by positivity
  have big8 : 8 * E ^ 2 * p ≤ R ^ 2 := by nlinarith [sq_nonneg s, mul_pos G0 q0]
  have Gq : G * q ≤ R ^ 2 := by nlinarith [sq_nonneg s]
  have Rq : q ≤ R ^ 2 := by nlinarith
  have sR : |s| ≤ R := abs_le_of_sq_le_sq (by nlinarith [mul_pos G0 q0]) R0.le
  -- how many goes it takes
  set i := ⌈R ^ 2 / (G * q)⌉₊ with hi
  have i1 : R ^ 2 ≤ G * (i * q) := by
    have := (div_le_iff₀ (mul_pos G0 q0)).1 (Nat.le_ceil (R ^ 2 / (G * q)))
    rw [← hi] at this; linarith
  have i2 : G * (i * q) ≤ 2 * R ^ 2 := by
    have := Nat.ceil_lt_add_one (show 0 ≤ R ^ 2 / (G * q) by positivity)
    calc G * (i * q) = i * (G * q) := by ring
      _ ≤ (R ^ 2 / (G * q) + 1) * (G * q) := by gcongr
      _ = R ^ 2 + G * q := by field_simp
      _ ≤ _ := by linarith
  have i3 : (i : ℝ) ≤ N / 2 := by
    have h2 : (i : ℝ) ≤ 2 * R ^ 2 / (G * q) := by rw [le_div_iff₀ (by positivity)]; linarith
    refine h2.trans ?_
    rw [R2]
    have : 2 * (F * T * (4 * l)) / (G * q) = 16 * T / (G * q) * (F * l) / 2 := by ring
    rw [this]; linarith
  have i4 : i ≤ N := by have : (i : ℝ) ≤ N := by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
                        exact_mod_cast this
  -- it stops
  have stop : ∀ m < N, ∀ h, held M h ≤ p + i * q → tally M h ≤ -R → act m h = false := fun m hm h' hp' hs' => by
    refine halts hY (l := 4 * l) hE R0 ?_ ?_ (hl m hm h') ?_ hs'
    · rw [← hq, R2]
      have h1 : ((δ m + 1 : ℕ) : ℝ) ≤ F := by rw [hF]; exact_mod_cast Nat.succ_le_succ (hD m hm)
      have h2 : q ≤ T := by nlinarith [sq_nonneg s]
      gcongr
    · have h1 : ((δ m + X m : ℕ) : ℝ) ≤ W := by exact_mod_cast hX m hm
      have h2 : Real.exp (-(4 * l / 2)) = (W ^ 2 : ℝ)⁻¹ := by
        rw [Real.exp_neg, show 4 * l / 2 = (2 : ℕ) * l by push_cast; ring, Real.exp_natCast_mul, hl', Real.exp_log W0]
      rw [h2]
      calc _ ≤ (W : ℝ) * (W ^ 2 : ℝ)⁻¹ := by gcongr
        _ = 1 / W := by field_simp
        _ ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) W2
        _ < _ := by linarith
    · exact room hE R0.le (held_pos h').le (by positivity) hp' (by rw [← hG]; exact i2) big8
  have main := halted hY N stop N i 0 (by omega) h le_rfl
  refine le_trans ?_ main
  have r1 : 1 / R ≤ Y := by
    rw [div_le_iff₀ R0]
    have h1 : 1 ≤ (Y * R) ^ 2 := by
      have : Y ^ 2 * q = 1 := by rw [hq]; field_simp
      rw [mul_pow, ← this]; gcongr
    nlinarith [mul_pos hY R0]
  have gain := gains_part (M := M) hY h G1 R0 sR r1 i1 i2
  refine le_trans ?_ (mul_le_mul_right gain _)
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), Nat.cast_sub i4]
  refine ENNReal.ofReal_le_ofReal ?_
  have h5 : (N : ℝ) / 2 ≤ N - i := by linarith
  calc _ = (N : ℝ) / 2 * (dense M h * ((1 / R) ^ 2 / 2) * part G) := by rw [div_pow, R2]; field_simp; ring
    _ ≤ _ := by gcongr

/-- **So the plain agent, with any fixed share and any fixed factor.** It counts what isn't known at the end `a (m + 1)` times, plans `D` episodes at the most, and may miss its least by one part in `(m + 1) / e`. For all `a`, `D` and `e` it loses at least a number times `N / log N`. -/
theorem no_share (hY : 0 < Y) (h : H) (D a : ℕ) (ha : 0 < a) (e : ℝ≥0) : ∃ c > 0, ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ (δ : ℕ → ℕ) (act : ℕ → H → Bool), (∀ m, δ m ≤ D) →
    (∀ m h, line dare M better (δ m) (a * (m + 1) : ℕ) h (act m h) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ahead dare M better (δ m + 1) (a * (m + 1) : ℕ) h) →
    ENNReal.ofReal (c * (N / Real.log N)) ≤ lost dare M better act N 0 h := by
  obtain ⟨c, c0, K, K0, hc⟩ := no_weight (M := M) hY h (E := e * (D + 1 + a : ℕ)) (by positivity)
  -- log (a N + D) ≤ 2 log N from `a + D` on
  obtain ⟨N₁, h₁⟩ : ∃ N₁ : ℕ, ∀ N ≥ N₁, K * (((D + 1 : ℕ) : ℝ) * (2 * Real.log N)) ≤ N := by
    have := (Real.isLittleO_log_id_atTop.comp_tendsto tendsto_natCast_atTop_atTop).def (c := 1 / (K * (((D + 1 : ℕ) : ℝ) * 2))) (by positivity)
    obtain ⟨N₁, h₁⟩ := Filter.eventually_atTop.1 this
    refine ⟨max N₁ 1, fun N hN => ?_⟩
    have h2 := h₁ N (le_trans (le_max_left _ _) hN)
    have n1 : (1 : ℝ) ≤ N := by exact_mod_cast le_trans (le_max_right _ _) hN
    simp only [Function.comp, id, Real.norm_eq_abs, abs_of_nonneg (Real.log_nonneg n1), abs_of_nonneg (zero_le_one.trans n1)] at h2
    have k0 : 0 < K * (((D + 1 : ℕ) : ℝ) * 2) := by positivity
    rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ k0] at h2
    linarith
  refine ⟨c / (2 * (D + 1 : ℕ)), by positivity, max N₁ (a + D + 2), fun N hN δ act hD hl => ?_⟩
  have hN1 : N₁ ≤ N := le_trans (le_max_left _ _) hN
  have hN2 : a + D + 2 ≤ N := le_trans (le_max_right _ _) hN
  have N1 : (1 : ℝ) < N := by exact_mod_cast (by omega : 1 < N)
  have L0 : 0 < Real.log N := Real.log_pos N1
  set W := a * N + D with hW
  have W2 : 2 ≤ W := by nlinarith
  have WN : W ≤ N ^ 2 := by nlinarith
  have lW : Real.log W ≤ 2 * Real.log N := by
    rw [show 2 * Real.log N = Real.log ((N : ℝ) ^ 2) by rw [Real.log_pow]; norm_num]
    exact Real.log_le_log (by positivity) (by exact_mod_cast WN)
  have lW0 : 0 < Real.log W := Real.log_pos (by exact_mod_cast W2)
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (hc D N W δ (fun m => a * (m + 1)) act W2 (le_trans (by gcongr) (h₁ N hN1)) (fun m _ => hD m) (fun m hm => ?_) fun m hm h' => (hl m h').trans ?_)
  · calc _ = c * (N / (((D + 1 : ℕ) : ℝ) * (2 * Real.log N))) := by field_simp
      _ ≤ _ := by gcongr
  · have := hD m; nlinarith
  · rw [add_mul, one_mul]
    refine add_le_add le_rfl ?_
    have h1 := ahead_far (B := dare) (M := M) hY better_meas 0 (δ m + 1) (X := ((a * (m + 1) : ℕ) : ℝ≥0∞)) (ENNReal.natCast_ne_top _) h'
    rw [Nat.zero_add, ahead] at h1
    have mt : ((m + 1 : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
    have mz : ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero m
    have h2 : (((a * (m + 1) : ℕ) : ℝ≥0∞) + (δ m + 1 : ℕ)) ≤ ((m + 1 : ℕ) : ℝ≥0∞) * (D + 1 + a : ℕ) := by
      have := hD m
      exact_mod_cast (by nlinarith : a * (m + 1) + (δ m + 1) ≤ (m + 1) * (D + 1 + a))
    have e2 : ENNReal.ofReal (e * (D + 1 + a : ℕ)) = e * (D + 1 + a : ℕ) := by
      rw [ENNReal.ofReal_mul (p := (e : ℝ)) e.coe_nonneg, ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_natCast]
    rw [e2]
    calc _ ≤ e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ((((m + 1 : ℕ) : ℝ≥0∞) * (D + 1 + a : ℕ)) * cert dare M better h') := by
          refine mul_le_mul_right (h1.trans (mul_le_mul_left h2 _)) _
      _ = (((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ((m + 1 : ℕ) : ℝ≥0∞)) * (e * (D + 1 + a : ℕ) * cert dare M better h') := by ring
      _ = _ := by rw [ENNReal.inv_mul_cancel mz mt, one_mul]
end Missing

section Draws
variable {H Ω : Type*} [MeasurableSpace H] [MeasurableSpace Ω] {Y : ℝ} {M : Mind Unit H Y}

/-- **No agent that draws**: whatever it draws, by any law, before or as it goes, and though it is told `N`. -/
theorem no_agent_drawn (hY : 0 < Y) (μ : Measure Ω) [IsProbabilityMeasure μ] {σ : Ω → ℕ → H → Bool} (hσ : ∀ ω n, Measurable (σ ω n)) (h : H) {N : ℕ} (hN : 0 < N) :
    ENNReal.ofReal (dense M h * Y ^ 2 / 16 * Real.log N ^ 2) ≤ ∫⁻ ω, (∫⁻ w, M.bel h w * dare.lose M better (σ ω) N w h) ∂μ :=
  calc _ = ∫⁻ _, ENNReal.ofReal (dense M h * Y ^ 2 / 16 * Real.log N ^ 2) ∂μ := by simp
    _ ≤ _ := lintegral_mono fun ω => no_agent hY (hσ ω) h hN
end Draws

/-! ### Where every way tells the same, and one hopes for more -/

section Uneven
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool}

/-- Two ways: one costs all of a number, the other half of it, in the mean over two courses. Every course tells the number once, with the same noise. -/
noncomputable def uneven : Body Unit Bool Bool 1 where
  p u o := if u then (if o then 1 else 0) else (if o then 3 / 4 else 1 / 4)
  key _ _ o _ := if o then -1 else 1
  fare _ := 0
  nn u o := by cases u <;> cases o <;> norm_num
  one u := by cases u <;> norm_num
  mp _ := measurable_of_countable _
  mkey _ _ := measurable_of_countable _
  mfare := measurable_const

/-- The best pay there. -/
noncomputable def dear (v : Unit → ℝ) : ℝ := max (-v ()) (-v () / 2)

lemma dear_meas : Measurable dear := (measurable_pi_apply _).neg.max ((measurable_pi_apply _).neg.div_const _)

lemma uneven_keys (u : Bool) : uneven.keys u = fun _ => if u then -1 else -1 / 2 := by
  funext x; cases u <;> simp [Body.keys, uneven] <;> norm_num

lemma uneven_pay (v : Unit → ℝ) (u) : uneven.pay v u = if u then -v () else -v () / 2 := by
  rw [Body.pay, uneven_keys]; cases u
  · simp [uneven, dotProduct]; ring
  · simp [uneven, dotProduct]

lemma dear_best (v : Unit → ℝ) : ∃ u, uneven.pay v u = dear v := by
  rcases le_total (-v ()) (-v () / 2) with h | h
  · exact ⟨false, by simp [uneven_pay, dear, h]⟩
  · exact ⟨true, by simp [uneven_pay, dear, h]⟩

lemma dear_up (v : Unit → ℝ) (u) : uneven.pay v u ≤ dear v := by
  rw [uneven_pay, dear]; split_ifs
  exacts [le_max_left _ _, le_max_right _ _]

/-- There every way tells of the difference. -/
lemma uneven_tells : Tells uneven 1 := fun u o _ a b y => by
  rw [uneven_keys, uneven_keys]
  cases o <;> cases a <;> cases b <;> simp [uneven, dotProduct] <;> nlinarith [sq_nonneg (y ())]

/-- An answer about the number and the other way round of it about its opposite are the same news. -/
lemma turned (h : H) (y : ℝ) : Same M (M.nx h (fun _ => -1) (-y)) (M.nx h (fun _ => 1) y) := by
  have e : (fun _ => -1 : Unit → ℝ) = -(fun _ => 1) := rfl
  have g : Belief.gain (Y ^ 2) (M.C h) (-(fun _ => 1)) = -Belief.gain (Y ^ 2) (M.C h) (fun _ => 1) := by
    simp only [Belief.gain, Belief.spread, mulVec_neg, neg_dotProduct_neg, smul_neg]
  refine ⟨?_, ?_⟩
  · rw [M.C_nx, M.C_nx, e, Belief.stepP, Belief.stepP, g, Belief.kda, Belief.kda]
    congr 1
    · simp [neg_vecMulVec, vecMulVec_neg]
    · ext; simp [vecMulVec_apply]
  · rw [M.mean_nx, M.mean_nx, e, g, smul_neg, ← neg_smul, neg_dotProduct]
    congr 2; ring

/-- **An episode tells the same, whichever way it goes**, and what the plain body's way to go tells. -/
lemma either {f : (Unit → ℝ) → H → ℝ≥0∞} (hf : ∀ w, Flat M (f w)) (u o w h) : uneven.tell M f u o 1 w h = dare.tell M f true () 1 w h := by
  have ez : dare.key 0 true () = fun _ => 1 := by funext _; simp [dare]
  simp only [Body.tell, ez]
  cases o
  · have e : uneven.key 0 u false = fun _ => 1 := by funext _; simp [uneven]
    rw [e]
  · have e : uneven.key 0 u true = fun _ => -1 := by funext _; simp [uneven]
    rw [e, ← lintegral_neg_eq_self]
    refine lintegral_congr fun y => ?_
    rw [hf w _ _ (turned h y)]
    congr 1
    simp only [nrm, Belief.normal, dotProduct]
    congr 3
    simp only [neg_one_mul, one_mul, sum_neg_distrib]
    ring

lemma after_same {f : (Unit → ℝ) → H → ℝ≥0∞} (hf : ∀ w, Flat M (f w)) (h u) : after uneven M f h u = after dare M f h true := by
  rw [after_go, after]
  simp only [either hf]
  rw [← sum_mul, chances, one_mul]

lemma next_same {f : H → ℝ≥0∞} (hf : Flat M f) (h u) : next uneven M f h u = next dare M f h true := after_same (fun _ => hf) h u

/-! #### What hoping loses there -/

lemma shift (c : ℝ) (i : ℕ) (v s : ℝ) : low Y 0 i v (s - c) = low Y (-c) i v s := by
  rw [low_eq, low_eq, neg_zero, neg_neg, show s - c + i * (v * (Y ^ 2)⁻¹) = (s + i * (v * (Y ^ 2)⁻¹)) + -c by ring, ← ProbabilityTheory.gaussianReal_map_add_const,
    Measure.map_apply (by fun_prop) measurableSet_Iic]
  congr 1; ext t; simp

/-- How low the sum of the answers is held after `m` episodes: half the widths it hopes for. -/
noncomputable def bar (m : ℕ) (p : ℝ) : ℝ := hope m / 2 * √p

/-- What the dear way costs too much in the world `w`, times the chance to be under the bar of the episode `m`, `i` episodes from now. -/
noncomputable def caught (Y : ℝ) (M : Mind Unit H Y) (m i : ℕ) (w : Unit → ℝ) (h : H) : ℝ≥0∞ := ENNReal.ofReal (w () / 2) * low Y 0 i (w ()) (tally M h - bar m (held M h + i * (Y ^ 2)⁻¹))

lemma caught_meas (m i : ℕ) : Measurable fun q : (Unit → ℝ) × H => caught Y M m i q.1 q.2 := by
  have m1 : Measurable fun q : (Unit → ℝ) × H => q.1 () := (measurable_pi_apply ()).comp measurable_fst
  have m2 : Measurable fun q : (Unit → ℝ) × H => tally M q.2 := tally_meas.comp measurable_snd
  have m3 : Measurable fun q : (Unit → ℝ) × H => held M q.2 := held_meas.comp measurable_snd
  unfold caught bar
  exact (m1.div_const _).ennreal_ofReal.mul ((low_meas (Y := Y) 0 i).comp (m1.prodMk (m2.sub (((m3.add_const _).sqrt).const_mul _))))

lemma caught_flat (m i : ℕ) (w) : Flat M (caught Y M m i w) := fun h h' s => by rw [caught, caught, same_held s, same_tally s]

lemma caught_next (hY : 0 < Y) (m i : ℕ) (h u) : next uneven M (mean M (caught Y M m i)) h u = mean M (caught Y M m (i + 1)) h := by
  rw [next_same fun h h' s => by simp only [mean, s.bel M, caught_flat m i _ h h' s], next_mean dare M hY (caught_meas m i), after_go]
  refine lintegral_congr fun w => congrArg _ ?_
  have ez : dare.key 0 true () = fun _ => 1 := by funext _; simp [dare]
  have e : dare.tell M (caught Y M m i) true () 1 w h = ENNReal.ofReal (w () / 2) * dare.tell M (fun w h' => low Y (-bar m (held M h + (Y ^ 2)⁻¹ + i * (Y ^ 2)⁻¹)) i (w ()) (tally M h')) true () 1 w h := by
    simp only [Body.tell, ez]
    rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_congr fun y => ?_
    rw [caught, held_go hY, shift]; ring
  rw [e, low_go hY, caught, shift]
  congr 4; push_cast; ring

/-- Under the bar the rival takes the dear way. -/
lemma caught_now (hl : Hopes uneven M act) (m : ℕ) (h : H) : mean M (caught Y M m 0) h ≤ lacks uneven M dear h (act m h) := by
  refine lintegral_mono fun w => mul_le_mul_right ?_ _
  rw [caught, Nat.cast_zero, zero_mul, add_zero]
  by_cases hs : tally M h - bar m (held M h) ≤ -0
  · have p0 := held_pos (M := M) h
    have r0 : 0 < √(held M h) := Real.sqrt_pos.2 p0
    have a1 : act m h = true := by
      by_contra ha
      have ha : act m h = false := by simpa using ha
      have h1 := hl m h true
      have hp : 0 < hope m := Real.sqrt_pos.2 (mul_pos (by norm_num) (Real.log_pos (by push_cast; linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)])))
      have wt : ∀ c : ℝ, wid M h (fun _ => c) = |c| / √(held M h) := fun c => by
        have : (fun _ => c : Unit → ℝ) ⬝ᵥ M.C h *ᵥ (fun _ => c) = c ^ 2 / held M h := by
          simp only [dotProduct, mulVec, univ_unique, PUnit.default_eq_unit, sum_singleton, C_is]; ring
        rw [wid, this, Real.sqrt_div (sq_nonneg c), Real.sqrt_sq_eq_abs]
      rw [ha, uneven_pay, uneven_pay, uneven_keys, uneven_keys, wt, wt, mean_is] at h1
      simp only [ite_true, Bool.false_eq_true, ite_false] at h1
      rw [show |(-1 : ℝ)| = 1 by norm_num, show |(-1 / 2 : ℝ)| = 1 / 2 by norm_num [abs_of_neg]] at h1
      have h2 : hope m * (1 / √(held M h)) ≤ tally M h / held M h := by linarith [show hope m * (1 / 2 / √(held M h)) = hope m * (1 / √(held M h)) / 2 by ring]
      have h3 : hope m * √(held M h) ≤ tally M h := by
        rw [le_div_iff₀ p0] at h2
        calc _ = hope m * (1 / √(held M h)) * (√(held M h) * √(held M h)) := by field_simp
          _ ≤ _ := by rw [Real.mul_self_sqrt p0.le]; exact h2
      rw [bar] at hs
      nlinarith [mul_pos hp r0]
    rw [a1, uneven_pay]
    refine (mul_le_of_le_one_right zero_le (low_le _ _ _ _)).trans (ENNReal.ofReal_le_ofReal ?_)
    have := le_max_right (-w ()) (-w () / 2)
    rw [dear]; simp only [ite_true]; linarith
  · rw [low_nought 0 _ _ hs, mul_zero]; exact zero_le

lemma next_sum (f : ℕ → H → ℝ≥0∞) (hf : ∀ i, Measurable (f i)) (n h u) : ∑ i ∈ range n, next uneven M (f i) h u ≤ next uneven M (fun h => ∑ i ∈ range n, f i h) h u := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [sum_range_succ]
    rw [next_add uneven M (f := fun h => ∑ i ∈ range n, f i h) (Finset.measurable_sum _ fun i _ => hf i)]
    exact add_le_add ih le_rfl

/-- **What it loses is no less than all of that, episode by episode.** -/
lemma piled (hY : 0 < Y) (hl : Hopes uneven M act) (n) : ∀ m h, ∑ i ∈ range n, mean M (caught Y M (m + i) i) h ≤ lost uneven M dear act n m h := by
  induction n with
  | zero => intro m h; simp
  | succ n ih =>
    intro m h
    rw [sum_range_succ', lost, add_comm]
    refine add_le_add (caught_now hl m h) ?_
    calc _ = ∑ i ∈ range n, next uneven M (mean M (caught Y M (m + 1 + i) i)) h (act m h) := sum_congr rfl fun i _ => by rw [caught_next hY, show m + (i + 1) = m + 1 + i by ring]
      _ ≤ _ := (next_sum _ (fun i => mean_meas M (caught_meas _ i)) n h _).trans (next_mono uneven M (ih (m + 1)) h _)

/-- The chance to be within one width under the mean, at the least. -/
noncomputable def bit : ℝ := (√(2 * Real.pi))⁻¹ * Real.exp (-(1 / 2))

lemma bit_pos : 0 < bit := by unfold bit; positivity

lemma bit_le {i : ℕ} {v s : ℝ} (hi : 0 < i * (Y ^ 2)⁻¹) (h : s + i * (v * (Y ^ 2)⁻¹) ≤ 0) : ENNReal.ofReal bit ≤ low Y 0 i v s := by
  rw [low_eq, neg_zero]
  set V := i * (Y ^ 2)⁻¹ with hV
  set a := s + i * (v * (Y ^ 2)⁻¹)
  have r0 : 0 < √V := Real.sqrt_pos.2 hi
  have r2 : √V ^ 2 = V := Real.sq_sqrt hi.le
  have h1 := piece (a := a) (x := a - √V) (b := √V) (r := V) hi r0.le fun t ht => by
    obtain ⟨t1, t2⟩ := ht
    rw [← r2]; exact sq_le_sq' (by linarith) (by linarith)
  refine le_trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_)) (h1.trans (measure_mono fun t ht => by have := ht.2; simp only [Set.mem_Iic]; linarith))
  rw [bit, Real.sqrt_mul (by positivity) V, show V / (2 * V) = 1 / 2 by field_simp]
  field_simp

/-- After `i` episodes it still takes the dear way in the worlds within `√(log i / i)` of nought. -/
lemma caught_ge (hY : 0 < Y) (h : H) {i : ℕ} (i0 : 0 < i) (hi : 16 * tally M h ^ 2 ≤ i * (Y ^ 2)⁻¹) : ENNReal.ofReal (dense M h * bit * Y ^ 2 / 32 * (Real.log (i + 2 : ℕ) / i)) ≤ mean M (caught Y M i i) h := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have p0 := held_pos (M := M) h
  have i1 : (1 : ℝ) ≤ i := by exact_mod_cast i0
  have V0 : 0 < i * (Y ^ 2)⁻¹ := by positivity
  set V := i * (Y ^ 2)⁻¹ with hV
  have r0 : 0 < √V := Real.sqrt_pos.2 V0
  have r2 : √V ^ 2 = V := Real.sq_sqrt V0.le
  have hh := hope_sq i
  have g1 : 1 ≤ hope i := by
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 2 by norm_num)
    have h2 := Real.log_le_log (by norm_num) (show (2 : ℝ) ≤ (i + 2 : ℕ) by push_cast; linarith)
    norm_num at h1
    nlinarith [hope_nn i]
  set r := hope i / (4 * √V) with hr
  have rp : 0 < r := by positivity
  have r3 : r ^ 2 = Y ^ 2 * (Real.log (i + 2 : ℕ) / i) / 8 := by
    rw [hr, div_pow, mul_pow, r2, hh, hV]; field_simp; ring
  have rY : r ≤ Y := by
    refine (sq_le_sq₀ rp.le hY.le).1 ?_
    rw [r3]
    have h1 : Real.log (i + 2 : ℕ) ≤ i + 1 := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < (i + 2 : ℕ) by positivity)
      push_cast at this ⊢; linarith
    have h2 : Real.log (i + 2 : ℕ) / i ≤ 8 := by rw [div_le_iff₀ (by linarith)]; linarith
    nlinarith [sq_nonneg Y]
  have sb : |tally M h| ≤ √V / 4 := by
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    rw [div_pow, r2]; linarith
  have bb : √V / 2 * hope i ≤ bar i (held M h + V) := by
    rw [bar]
    have := Real.sqrt_le_sqrt (show V ≤ held M h + V by linarith)
    nlinarith [hope_nn i]
  calc _ = ENNReal.ofReal (dense M h * (r ^ 2 / 2)) * (ENNReal.ofReal (1 / 2) * ENNReal.ofReal bit) := by
        rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by have := dense_pos (M := M) h; positivity), r3]; congr 1; ring
    _ ≤ (∫⁻ w, M.bel h w * (Set.Ioc 0 r).indicator (fun v => ENNReal.ofReal v) (w ())) * (ENNReal.ofReal (1 / 2) * ENNReal.ofReal bit) := mul_le_mul_left (small_gains hY h rp.le rY) _
    _ = ∫⁻ w, M.bel h w * (Set.Ioc 0 r).indicator (fun v => ENNReal.ofReal v) (w ()) * (ENNReal.ofReal (1 / 2) * ENNReal.ofReal bit) := (lintegral_mul_const' _ _ (ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top)).symm
    _ ≤ _ := by
      refine lintegral_mono fun w => ?_
      rw [mul_assoc]
      refine mul_le_mul_right ?_ _
      by_cases hw : w () ∈ Set.Ioc 0 r
      · rw [Set.indicator_of_mem hw, caught, div_eq_mul_one_div (w ()), ENNReal.ofReal_mul hw.1.le, mul_assoc]
        refine mul_le_mul_right (mul_le_mul_right (bit_le V0 ?_) _) _
        have h1 : i * (w () * (Y ^ 2)⁻¹) = w () * V := by rw [hV]; ring
        have h2 : w () * V ≤ hope i * √V / 4 := by
          calc _ ≤ r * V := mul_le_mul_of_nonneg_right hw.2 V0.le
            _ = hope i / (4 * √V) * √V ^ 2 := by rw [r2]
            _ = _ := by field_simp
        have h3 := (abs_le.1 sb).2
        rw [h1]
        nlinarith
      · rw [Set.indicator_of_notMem hw, zero_mul]; exact zero_le

/-- The sum of `log i / i`. -/
lemma logs {j : ℕ} (hj : 0 < j) {N : ℕ} (hN : j ≤ N) : (Real.log N ^ 2 - Real.log j ^ 2) / 2 ≤ ∑ i ∈ Ico j N, Real.log (i + 2 : ℕ) / i := by
  induction N, hN using Nat.le_induction with
  | base => simp
  | succ n hn ih =>
    rw [Finset.sum_Ico_succ_top hn]
    have n0 : (0 : ℝ) < n := by exact_mod_cast lt_of_lt_of_le hj hn
    have n1 : (1 : ℝ) ≤ n := by exact_mod_cast lt_of_lt_of_le hj hn
    have a0 := Real.log_nonneg n1
    have h1 : Real.log (n + 1 : ℕ) ≤ Real.log (n + 2 : ℕ) := Real.log_le_log (by positivity) (by push_cast; linarith)
    have h2 : Real.log n ≤ Real.log (n + 1 : ℕ) := Real.log_le_log n0 (by push_cast; linarith)
    have h3 : Real.log (n + 1 : ℕ) - Real.log n ≤ 1 / n := by
      rw [← Real.log_div (by positivity) n0.ne']
      refine (Real.log_le_sub_one_of_pos (by positivity)).trans (le_of_eq ?_)
      push_cast; field_simp; ring
    have h4 : Real.log (n + 1 : ℕ) ^ 2 - Real.log n ^ 2 ≤ 2 * (Real.log (n + 2 : ℕ) / n) := by
      calc _ = (Real.log (n + 1 : ℕ) - Real.log n) * (Real.log (n + 1 : ℕ) + Real.log n) := by ring
        _ ≤ 1 / n * (2 * Real.log (n + 2 : ℕ)) := mul_le_mul h3 (by linarith) (by linarith) (by positivity)
        _ = _ := by ring
    linarith

/-- **The rival that hopes loses `log² N` where every way tells the same.** At any noise and from any belief, in a body with two ways. -/
theorem hope_loses (hY : 0 < Y) (h : H) : ∃ c > 0, ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ act : ℕ → H → Bool, Hopes uneven M act → ENNReal.ofReal (c * Real.log N ^ 2) ≤ lost uneven M dear act N 0 h := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have b0 := dense_pos (M := M) h
  have b1 := bit_pos
  set j := ⌈16 * tally M h ^ 2 / (Y ^ 2)⁻¹⌉₊ + 1 with hj
  have j0 : 0 < j := Nat.succ_pos _
  refine ⟨dense M h * bit * Y ^ 2 / 128, by positivity, j ^ 2, fun N hN act hl => ?_⟩
  have jN : j ≤ N := le_trans (by nlinarith) hN
  have lj : 0 ≤ Real.log j := Real.log_nonneg (by exact_mod_cast j0)
  have h1 : 2 * Real.log j ≤ Real.log N := by
    rw [show 2 * Real.log j = Real.log ((j : ℝ) ^ 2) by rw [Real.log_pow]; norm_num]
    exact Real.log_le_log (by positivity) (by exact_mod_cast hN)
  have h2 := logs j0 jN
  have main := piled hY hl N 0 h
  simp only [zero_add] at main
  refine le_trans ?_ main
  calc _ ≤ ENNReal.ofReal (∑ i ∈ Ico j N, dense M h * bit * Y ^ 2 / 32 * (Real.log (i + 2 : ℕ) / i)) := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [← mul_sum]
        have : Real.log N ^ 2 / 4 ≤ (Real.log N ^ 2 - Real.log j ^ 2) / 2 := by nlinarith
        calc _ = dense M h * bit * Y ^ 2 / 32 * (Real.log N ^ 2 / 4) := by ring
          _ ≤ _ := by gcongr; linarith
    _ = ∑ i ∈ Ico j N, ENNReal.ofReal (dense M h * bit * Y ^ 2 / 32 * (Real.log (i + 2 : ℕ) / i)) := ENNReal.ofReal_sum_of_nonneg fun i _ => by
        have := Real.log_nonneg (show (1 : ℝ) ≤ (i + 2 : ℕ) by push_cast; linarith [(Nat.cast_nonneg i : (0 : ℝ) ≤ i)])
        positivity
    _ ≤ ∑ i ∈ Ico j N, mean M (caught Y M i i) h := sum_le_sum fun i hi => by
        have h3 := (mem_Ico.1 hi).1
        refine caught_ge hY h (by omega) ?_
        have h4 : 16 * tally M h ^ 2 / (Y ^ 2)⁻¹ ≤ i := (Nat.le_ceil _).trans (by exact_mod_cast (by omega : ⌈16 * tally M h ^ 2 / (Y ^ 2)⁻¹⌉₊ ≤ i))
        rwa [div_le_iff₀ q0] at h4
    _ ≤ _ := sum_le_sum_of_subset (fun i hi => mem_range.2 (mem_Ico.1 hi).2)

/-! #### What the equation loses there -/

/-- An agent that takes the least by what is known loses what any other such agent does. -/
lemma alike {a b : ℕ → H → Bool} (ha : ∀ m h, lacks uneven M dear h (a m h) = cert uneven M dear h) (hb : ∀ m h, lacks uneven M dear h (b m h) = cert uneven M dear h) (n) :
    ∀ m, Flat M (lost uneven M dear a n m) ∧ lost uneven M dear a n m = lost uneven M dear b n m := by
  induction n with
  | zero => exact fun m => ⟨fun _ _ _ => rfl, rfl⟩
  | succ n ih =>
    intro m
    obtain ⟨f, e⟩ := ih (m + 1)
    have g : ∀ h, lost uneven M dear a (n + 1) m h = cert uneven M dear h + next dare M (lost uneven M dear a n (m + 1)) h true := fun h => by rw [lost, ha, next_same f]
    refine ⟨fun h h' s => ?_, funext fun h => ?_⟩
    · rw [g, g, cert_flat h h' s]; exact congrArg _ (next_flat dare M f true h h' s)
    · rw [g, lost, hb, ← e, next_same f]

/-- **Whatever it says comes after, an agent that takes the least of what it loses now and what comes after is right there**: the second is the same for either way. It loses no more than a number times `log N`. -/
theorem least_right (hY : 0 < Y) (h : H) : ∃ C : ℝ, ∀ (V : ℕ → H → ℝ≥0∞) (act : ℕ → H → Bool), (∀ m, Flat M (V m)) → (∀ m h, next uneven M (V m) h true ≠ ⊤) →
    (∀ m h u, lacks uneven M dear h (act m h) + next uneven M (V m) h (act m h) ≤ lacks uneven M dear h u + next uneven M (V m) h u) → ∀ N : ℕ, 0 < N → lost uneven M dear act N 0 h ≤ ENNReal.ofReal (C * (1 + Real.log N)) := by
  obtain ⟨C, hC⟩ := every_way_tells uneven M hY dear_best dear_meas one_pos uneven_tells h
  obtain ⟨one, _, h1⟩ := there_is (B := uneven) (M := M) dear_meas (fun _ => 0)
  have right : ∀ (V : ℕ → H → ℝ≥0∞) (act : ℕ → H → Bool), (∀ m, Flat M (V m)) → (∀ m h, next uneven M (V m) h true ≠ ⊤) →
      (∀ m h u, lacks uneven M dear h (act m h) + next uneven M (V m) h (act m h) ≤ lacks uneven M dear h u + next uneven M (V m) h u) → ∀ m h, lacks uneven M dear h (act m h) = cert uneven M dear h := fun V act hV hf hl m h => by
    refine le_antisymm (le_iInf fun u => ?_) (iInf_le _ _)
    have h2 := hl m h u
    rw [next_same (hV m) h (act m h), next_same (hV m) h u] at h2
    exact (ENNReal.add_le_add_iff_right (by rw [← next_same (hV m) h true]; exact hf m h)).1 h2
  have ends : ∀ (X : ℕ) h, next uneven M (fun h => (X : ℝ≥0∞) * cert uneven M dear h) h true ≠ ⊤ := fun X h => by
    rw [next_mul uneven M (ENNReal.natCast_ne_top _)]
    exact ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (ne_top_of_le_ne_top (lacks_finite hY dear_best h true) ((cert_next hY dear_meas h true).trans (iInf_le _ true)))
  have r1 := right (fun m => ahead uneven M dear 0 (m + 1 : ℕ)) one (fun m => ahead_flat 0 _) (fun m h => ends (m + 1) h) fun m h u => by
    have := h1 m h
    rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at this
    exact this.trans (iInf_le _ u)
  refine ⟨C, fun V act hV hf hl N hN => ?_⟩
  rw [(alike (right V act hV hf hl) r1 N 0).2]
  exact hC one h1 N hN

/-- **The agent by its own critic loses no more than a number times `log N` there**, where the rival loses `log² N`. -/
theorem own_right (hY : 0 < Y) : ∃ (W : ℕ → H → ℝ≥0∞) (act : ℕ → H → Bool), OwnCritic.Own uneven M dear W ∧ (∀ m, Measurable (act m)) ∧ OwnCritic.Follows uneven M dear W 0 act ∧
    ∀ h, ∃ C : ℝ, ∀ N : ℕ, 0 < N → lost uneven M dear act N 0 h ≤ ENNReal.ofReal (C * (1 + Real.log N)) := by
  obtain ⟨W, hO, hW, e⟩ := OwnCritic.own_is (B := uneven) (M := M) dear_meas
  obtain ⟨act, ha, hF⟩ := OwnCritic.goes_by (B := uneven) (M := M) dear_meas hW
  refine ⟨W, act, hO, ha, hF, fun h => ?_⟩
  obtain ⟨C, hC⟩ := least_right (M := M) hY h
  refine ⟨C, fun N hN => hC (fun m => W (m + 1)) act (fun m h h' s => ?_) (fun m h => ?_) (fun m h u => ?_) N hN⟩
  · rw [e]; exact iSup_congr fun d => OwnCritic.used_flat d (m + 1) h h' s
  · refine ne_top_of_le_ne_top ?_ ((next_mono uneven M (g := fun h => ((m + 1 + 1 : ℕ) : ℝ≥0∞) * cert uneven M dear h) (fun h => (hO (m + 1) h).trans_le (min_le_left _ _)) h true).trans (next_mul uneven M (ENNReal.natCast_ne_top _) h true).le)
    exact ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (ne_top_of_le_ne_top (lacks_finite hY dear_best h true) ((cert_next hY dear_meas h true).trans (iInf_le _ true)))
  · have := hF m h
    rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at this
    exact this.trans (iInf_le _ u)
end Uneven

end UntilWrongAnyBody
end OneLine
end Bamdp

#print axioms Bamdp.OneLine.UntilWrongAnyBody.no_weight
#print axioms Bamdp.OneLine.UntilWrongAnyBody.no_share
#print axioms Bamdp.OneLine.UntilWrongAnyBody.no_agent_drawn
#print axioms Bamdp.OneLine.UntilWrongAnyBody.hope_loses
#print axioms Bamdp.OneLine.UntilWrongAnyBody.least_right
#print axioms Bamdp.OneLine.UntilWrongAnyBody.own_right
