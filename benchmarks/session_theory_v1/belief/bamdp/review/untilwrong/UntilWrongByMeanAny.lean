import BamdpDoubtByMean
import UntilWrongLinearKicks

/-!
# `BamdpDoubtByMean` beside any agent

`by_mean` bounds the agent that holds a mean, a sum and a clock by `A(w) Σ_n 1/(√n + n g(w))`; `floor_weakest` of the reading of `BamdpLinearKicks` has any agent lose the same sum, but for a factor. Here the two are put together.

`near_by_mean`: one factor `K`, free of `N`, beside ANY agent with ANY record that holds the exact belief, in every linear body whose acts reach every direction and whose best lists tell more the further the world lies from some world `w₀` (`Grows`). `moves_by_mean`: so for every body of linear moves from nought with kicks of mean nought, any square costs, any paid sides of the place: what `one_moves` says of the agent with the exact filter. `told_near`: what the best list tells least of moves no faster with the world than `by_mean` asks.

`K` hangs on the body, the noise, the belief at the start and the mean the agent starts from. No size is claimed; it comes from lemmas that only say there is one. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace DoubtByMean
open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes LinearKicks LinearKicks.Checks
local notation "‖" x "‖²" => square x

section Any
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Nonempty k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y}

/-- What the best list tells least of, from one world to the next. -/
lemma told_near : ∃ R : ℝ, 0 ≤ R ∧ ∀ m w, least_told E Y L w ≤ 2 * least_told E Y L m + R * ‖m - w‖² := by
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  set S := ∑ i, ‖E.bend L i‖² with hS
  have S0 : 0 ≤ S := sum_nonneg fun _ _ => sq_nn _
  refine ⟨2 * reach E Y L * S, by positivity, fun m w => ?_⟩
  obtain ⟨y, y1, hy⟩ := weakest_is (E := E) (Y := Y) (L := L) m
  have h1 := (weakest_le (E := E) (Y := Y) (L := L) w y1).trans (shows_near (E.best L m) (E.best L w) y)
  have h2 : (E.best L w - E.best L m) ⬝ᵥ E.H *ᵥ (E.best L w - E.best L m) ≤ S * ‖m - w‖² := by
    have e1 : E.best L w - E.best L m = E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ (w - m)) := by rw [Linear.best, Linear.best, ← mulVec_sub, mulVec_sub (E.slope L)ᵀ]; congr 1; abel
    have e2 : ‖m - w‖² = ‖w - m‖² := by rw [← neg_sub w m]; simp only [square, neg_dotProduct, dotProduct_neg, neg_neg]
    rw [e1, (undo E.pos _).1, dotProduct_comm, ← Linear.bend_sq, hS, Finset.sum_mul, e2]
    exact sum_le_sum fun i _ => cauchy _ _
  rw [hy, y1, mul_one] at h1
  have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 * reach E Y L)
  have m0 := weakest_nn (E := E) (Y := Y) (L := L) m
  have h4 : 0 ≤ 2 * reach E Y L * S * ‖m - w‖² := by have := sq_nn (m - w); positivity
  unfold least_told
  rcases le_total 1 (weakest E Y L m) with h | h
  · rw [min_eq_left h]; have := min_le_left 1 (weakest E Y L w); linarith
  · rw [min_eq_right h]; have := min_le_right 1 (weakest E Y L w); linarith

/-- Where the acts sway what is paid, there is a place that is paid. -/
lemma some_act {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) : 0 < L := by
  rcases Nat.eq_zero_or_pos L with rfl | h
  · obtain ⟨y, hy⟩ := round_some (k := k)
    have hy : y ⬝ᵥ y = 1 := hy
    have h1 := hb y
    simp only [bend_root, Linear.slope, range_zero, sum_empty, smul_zero, sum_const_zero, zero_mulVec, zero_dotProduct, hy] at h1
    norm_num at h1; linarith
  · exact h

/-- **Beside any agent**: who holds a mean, a sum and a clock loses no more than one factor times what anyone loses in the same `N` episodes. -/
theorem near_by_mean [Nonempty α] (hY : 0 < Y) {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) {w₀ : k → ℝ} (G : Grows E Y L w₀) (h : H) (m₀ : k → ℝ) :
    ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
      ∫⁻ w, M.bel h w * (E.body L).lose (beside M E L (told_tells (E := E) (Y := Y) (L := L)).meas) (E.peak L) (fun _ p => lives E L (least_told E Y L) p.2) N w (h, begins α L 0 m₀) ≤
        ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  have hC₀ := (M.pos h).posSemidef
  have hL := some_act hβ hb
  obtain ⟨R, R0, near⟩ := told_near (E := E) (Y := Y) (L := L)
  obtain ⟨a, ta, a0, ha⟩ := by_mean (E := E) hY hβ hb told_tells hL R0 near m₀
  obtain ⟨D, D0, hD⟩ := floor_weakest (M := M) hY hβ hb h
  obtain ⟨b, b0, hbs⟩ := weakest_size (E := E) (Y := Y) (L := L)
  obtain ⟨C, l2, C0, l20, hC⟩ := thin_tail (E := E) (Y := Y) (L := L) (M := M) hC₀ h 0
  obtain ⟨C', C'0, hC'⟩ := ta (l2 / 2) (by positivity)
  set lb := l2 / 2 with hlb
  have lb0 : 0 < lb := by positivity
  obtain ⟨c, μ, c0, μ0, hμ, hc⟩ := belief_low (M := M) h w₀ (lb / 2)
  set r := √(μ / (lb / 2)) with hr
  have r1 : 1 ≤ r := Real.one_le_sqrt.2 (by rw [le_div_iff₀ (by positivity), one_mul]; exact hμ)
  have r0 : 0 < r := by linarith
  have rr : lb / 2 * r ^ 2 = μ := by rw [hr, Real.sq_sqrt (by positivity)]; field_simp
  set g := least_told E Y L with hg
  have mg : Measurable g := told_tells.meas
  have mo : ∀ N, Measurable fun w => owed N (g w) := fun N => Finset.measurable_sum _ fun j _ => measurable_const.div ((mg.const_mul _).const_add _)
  set J : ℕ → ℝ≥0∞ := fun N => ∫⁻ x : k → ℝ, ENNReal.ofReal (bell μ x * owed N (g (w₀ + x))) with hJ
  set A := 2 * (C * C') * Real.exp (lb * (w₀ ⬝ᵥ w₀)) with hA
  have A0 : 0 < A := by positivity
  -- from above
  have up : ∀ N, 0 < N → ∫⁻ w, M.bel h w * (E.body L).lose (beside M E L (told_tells (E := E) (Y := Y) (L := L)).meas) (E.peak L) (fun _ p => lives E L g p.2) N w (h, begins α L 0 m₀) ≤ ENNReal.ofReal (r ^ Fintype.card k * A) * J N := fun N hN => by
    set f : (k → ℝ) → ℝ≥0∞ := fun x => ENNReal.ofReal (A * bell (lb / 2) x * owed N (g (w₀ + x))) with hf
    have mf : Measurable f := (((bell_meas _).const_mul _).mul ((mo N).comp (measurable_const_add w₀))).ennreal_ofReal
    have each : ∀ w, M.bel h w * (E.body L).lose (beside M E L (told_tells (E := E) (Y := Y) (L := L)).meas) (E.peak L) (fun _ p => lives E L g p.2) N w (h, begins α L 0 m₀) ≤ ENNReal.ofReal (2 * (C * C') * bell lb w * owed N (g w)) := fun w => by
      have o0 := owed_nn N (told_nn (E := E) (Y := Y) (L := L) w)
      have e2 := hC w
      simp only [zero_mulVec, dotProduct_zero, add_zero, mul_one] at e2
      have e3 : M.bel h w ≤ ENNReal.ofReal (C * bell l2 w) := by
        refine le_trans ?_ e2
        have b1 := bulk_one (E := E) (Y := Y) (L := L) hC₀ w
        calc _ = M.bel h w * ENNReal.ofReal 1 := by rw [ENNReal.ofReal_one, mul_one]
          _ ≤ _ := mul_le_mul_right (ENNReal.ofReal_le_ofReal (by nlinarith)) _
      have b2 : 0 ≤ C * bell l2 w := mul_nonneg C0.le (Real.exp_pos _).le
      have e4 : a w * ∑ n ∈ range N, 1 / (√(n + 1 : ℝ) + (n + 1) * g w) ≤ C' * Real.exp (lb * (w ⬝ᵥ w)) * (2 * owed N (g w)) :=
        mul_le_mul (hC' w) (same_sum N (told_nn w)) (sum_nonneg fun n _ => by have := told_nn (E := E) (Y := Y) (L := L) w; positivity) (by positivity)
      calc _ ≤ ENNReal.ofReal (C * bell l2 w) * ENNReal.ofReal (C' * Real.exp (lb * (w ⬝ᵥ w)) * (2 * owed N (g w))) := mul_le_mul' e3 ((ha M h w N).trans (ENNReal.ofReal_le_ofReal e4))
        _ = _ := by
          rw [← ENNReal.ofReal_mul b2]
          congr 1
          have : bell l2 w * Real.exp (lb * (w ⬝ᵥ w)) = bell lb w := by rw [bell, bell, ← Real.exp_add]; congr 1; rw [hlb]; ring
          rw [← this]; ring
    calc _ ≤ ∫⁻ w, ENNReal.ofReal (2 * (C * C') * bell lb w * owed N (g w)) := lintegral_mono each
      _ = ∫⁻ x, ENNReal.ofReal (2 * (C * C') * bell lb (w₀ + x) * owed N (g (w₀ + x))) := (lintegral_add_left_eq_self (fun w => ENNReal.ofReal (2 * (C * C') * bell lb w * owed N (g w))) w₀).symm
      _ ≤ ∫⁻ x, f x := lintegral_mono fun x => ENNReal.ofReal_le_ofReal (by
          have o0 := owed_nn N (told_nn (E := E) (Y := Y) (L := L) (w₀ + x))
          have := bell_moved lb0 w₀ x
          calc _ ≤ 2 * (C * C') * (Real.exp (lb * (w₀ ⬝ᵥ w₀)) * bell (lb / 2) x) * owed N (g (w₀ + x)) := by gcongr
            _ = _ := by rw [hA]; ring)
      _ = ENNReal.ofReal (r ^ Fintype.card k) * ∫⁻ x, f (r • x) := stretch r0 f mf
      _ ≤ ENNReal.ofReal (r ^ Fintype.card k) * ∫⁻ x, ENNReal.ofReal A * ENNReal.ofReal (bell μ x * owed N (g (w₀ + x))) := by
          refine mul_le_mul_right (lintegral_mono fun x => ?_) _
          rw [← ENNReal.ofReal_mul A0.le]
          refine ENNReal.ofReal_le_ofReal ?_
          rw [bell_stretch, rr, mul_assoc]
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (owed_anti hN (told_nn _) (told_grows G r1 x)) (Real.exp_pos _).le) A0.le
      _ = _ := by rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]
  -- from below, as in `near_wide`
  have low : ∀ N, ∀ σ : ℕ → H → α → ℝ, 0 < N → (∀ n, Measurable (σ n)) → ENNReal.ofReal (c / (D * b)) * J N ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := fun N σ hN hσ => by
    refine le_trans ?_ (hD N hN σ hσ)
    rw [← lintegral_add_left_eq_self _ w₀, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_mono fun x => ?_
    have o0 := owed_nn N (told_nn (E := E) (Y := Y) (L := L) (w₀ + x))
    have q0 := self_nonneg' (w₀ + x)
    have b1 : 0 < bell μ x := Real.exp_pos _
    have w1 := weakest_nn (E := E) (Y := Y) (L := L) (w₀ + x)
    refine le_trans ?_ (mul_le_mul_left (hc x) _)
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : owed N (g (w₀ + x)) / (D * (b * (1 + (w₀ + x) ⬝ᵥ (w₀ + x)))) ≤ owed N (g (w₀ + x)) / (D * (1 + weakest E Y L (w₀ + x))) := by
      have := hbs (w₀ + x)
      gcongr
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h1 (by positivity))
    have : 0 < 1 + (w₀ + x) ⬝ᵥ (w₀ + x) := by linarith
    field_simp
  refine ⟨r ^ Fintype.card k * A * (D * b / c), by positivity, fun N hN σ hσ => (up N hN).trans ?_⟩
  calc _ = ENNReal.ofReal (r ^ Fintype.card k * A * (D * b / c)) * (ENNReal.ofReal (c / (D * b)) * J N) := by
        rw [← mul_assoc (ENNReal.ofReal _) (ENNReal.ofReal _), ← ENNReal.ofReal_mul (by positivity)]
        congr 2; field_simp
    _ ≤ _ := mul_le_mul_right (low N σ hN hσ) _

/-- **Every body of linear moves from nought, kicks of mean nought, any square costs, any paid sides of the place**: what `one_moves` says of the agent with the exact filter holds of the one that keeps a mean, a sum and a clock. -/
theorem moves_by_mean {x i : Type*} [Fintype x] [DecidableEq x] [Fintype i] [DecidableEq i] [Nonempty i] {T : LinearEpisodes.Moves k x i} {S : ℕ} [NeZero S] {p : O → ℝ} {ξ : ℕ → O → x → ℝ} (nn : ∀ o, 0 ≤ p o) (one : ∑ o, p o = 1)
    (h0 : T.x₀ = 0) (calm : ∀ s, ∑ o, p o • ξ s o = 0) (R : Reach T S L) (M : Mind k H Y) (hY : 0 < Y) (h : H) (m₀ : k → ℝ) :
    let E := shaken T S p nn one ξ
    ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → Fin S × i → ℝ, (∀ n, Measurable (σ n)) →
      ∫⁻ w, M.bel h w * (E.body L).lose (beside M E L (told_tells (E := E) (Y := Y) (L := L)).meas) (E.peak L) (fun _ p => lives E L (least_told E Y L) p.2) N w (h, begins (Fin S × i) L 0 m₀) ≤
        ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  intro E
  obtain ⟨β, β0, hβ⟩ := (shaken_reaches (nn := nn) (one := one) (ξ := ξ) R).much
  exact near_by_mean hY β0 hβ (shaken_steady (nn := nn) (one := one) (S := S) (L := L) h0 calm).grows h m₀
end Any
end DoubtByMean
end Bamdp

#print axioms Bamdp.DoubtByMean.near_by_mean
#print axioms Bamdp.DoubtByMean.moves_by_mean
