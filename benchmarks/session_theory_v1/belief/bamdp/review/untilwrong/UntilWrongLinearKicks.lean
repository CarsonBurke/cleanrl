import BamdpLinearKicks
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar

/-!
# A reading of `BamdpLinearKicks`

**The way isn't needed.** The file has one factor free of `N` where the best lists lead the paid places one way (`Alike`). `near_wide`: it is there for the same agent in every linear body whose acts reach every direction and whose best lists tell more the further the world lies from some world `w₀` (`Grows`). `one_steady`: so wherever how places go with the world doesn't hang on the kicks, and in the world `w₀` the best list leaves each paid place at nought in the mean (`Steady`). `one_moves`: so for every body of linear moves that starts at nought, with kicks of mean nought, any square costs on acts AND places, any of its sides paid; `one_moves_answered`: also if agent and rivals answer the kicks. `alike_steady`: `Alike` is a part of it.

**How.** `floor_weakest`: any agent loses at least a constant times `E Σ_{j<N} 1/(√N + j g(w))`, `g(w)` what the best list for `w` tells along the direction it tells LEAST of. `same_sum`: that is the sum of `by_shown` but for a factor two. So upper and lower bound go by the same number, and no count of missed directions is needed.

**`Alike` is narrow.** `walk_not_alike`: place and speed, two pushes, both paid along the way: not `Alike`, whatever the kicks. Its order isn't in `orders` either: with no kicks it is `N^(3/8)` (by hand: the least told goes with the fourth power of the distance to a line; computed, job 47980, powers .34 .36 .37 up to `N` = 10¹³). One kick in the last push: `N^(1/4)` (computed .25). In the first: a log. One missed direction, `floor_one` and `upper_one`, is right from both sides.

**`Told` asks for more than to be near the least.** `near_not_told`: four pushes, day nought: the list `0` is within a quarter of what isn't known of the least, and `Told` fails. By hand that is so only while `m + 1` is small beside the number of keys, so for a fixed body it is a start's worth.

**Numbers** (that walk, last push kicked by one, start `1`, noise `1`; computed, 200 lives, each ± one standard error). The agent loses 8.2 ± .6, 13.1 ± 1.3, 15.8 ± 1.5 at `N` = 100, 1000, 3000; living by the mean 10.2 ± .8, 28.6 ± 6, 53 ± 12. No kicks: 8.1, 15.7, 20.5 against 220, 2200, 6600. The proofs' constants: `any_kicks` about 3400 √N, less than the plain bound of three an episode only from `N` about 10⁶; `by_shown` has `48 big⁴`, about 6·10¹⁴. At `N` = 1000 neither says anything.

Not here: acts that don't reach every direction; a start off nought or kicks with a mean where no world leaves all paid places at nought; costs that change with the course; the size of the factor.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace LinearKicks
open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
namespace Checks
local notation "sure" => PricedEpisodes.doubt

/-! ### Two sums are one -/

section Sums

/-- What the floor gives in a world whose best list tells `g`: a life of `N` episodes, a test asked harder the fewer are left. -/
noncomputable def owed (N : ℕ) (g : ℝ) : ℝ := ∑ j ∈ range N, 1 / (√(N : ℝ) + j * g)

lemma owed_nn (N : ℕ) {g : ℝ} (hg : 0 ≤ g) : 0 ≤ owed N g := sum_nonneg fun _ _ => by positivity

lemma owed_anti {N : ℕ} (hN : 0 < N) {g g' : ℝ} (hg : 0 ≤ g) (h : g ≤ g') : owed N g' ≤ owed N g := sum_le_sum fun j _ => by
  have : 0 < √(N : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hN)
  exact one_div_le_one_div_of_le (by positivity) (by gcongr)

lemma owed_half {N : ℕ} (hN : 0 < N) {g : ℝ} (hg : 0 ≤ g) (h1 : g ≤ 1) : 1 / 2 ≤ owed N g := by
  have n1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have r1 : √(N : ℝ) ≤ N := Real.sqrt_le_iff.2 ⟨by linarith, by nlinarith⟩
  have r0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 (by linarith)
  calc (1 / 2 : ℝ) = ∑ _j ∈ range N, 1 / (2 * (N : ℝ)) := by rw [sum_const, card_range, nsmul_eq_mul]; field_simp
    _ ≤ _ := sum_le_sum fun j hj => by
      have j1 : (j : ℝ) ≤ N := by exact_mod_cast (mem_range.1 hj).le
      have := mul_le_mul j1 h1 hg (by linarith)
      exact one_div_le_one_div_of_le (by positivity) (by linarith)

/-- **What the agent may owe in a world is no more than twice what anybody owes**: the two sums over the life, that of `by_shown` and that of the floor, are the same integral. -/
lemma same_sum (N : ℕ) {g : ℝ} (hg : 0 ≤ g) : ∑ n ∈ range N, 1 / (√(n + 1 : ℝ) + (n + 1) * g) ≤ 2 * owed N g := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [owed]
  have n0 : (0 : ℝ) < N := by exact_mod_cast hN
  have r0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 n0
  have rr : √(N : ℝ) * √(N : ℝ) = N := Real.mul_self_sqrt n0.le
  -- a step of the root
  have step : ∀ n : ℕ, 1 / √(n + 1 : ℝ) ≤ 2 * (√(n + 1 : ℝ) - √(n : ℝ)) := fun n => by
    have a0 : 0 ≤ √(n : ℝ) := Real.sqrt_nonneg _
    have b0 : 0 < √(n + 1 : ℝ) := Real.sqrt_pos.2 (by positivity)
    have a2 : √(n : ℝ) ^ 2 = n := Real.sq_sqrt (by positivity)
    have b2 : √(n + 1 : ℝ) ^ 2 = n + 1 := Real.sq_sqrt (by positivity)
    rw [div_le_iff₀ b0]; nlinarith [sq_nonneg (√(n + 1 : ℝ) - √(n : ℝ))]
  rcases hg.eq_or_lt with rfl | g0
  · simp only [mul_zero, add_zero, owed, sum_const, card_range, nsmul_eq_mul]
    have h1 := sum_le_sum fun n (_ : n ∈ range N) => step n
    rw [← mul_sum] at h1
    have h2 := sum_range_sub (fun n : ℕ => √(n : ℝ)) N
    simp only [Nat.cast_add, Nat.cast_one, Nat.cast_zero, Real.sqrt_zero, sub_zero] at h2
    rw [h2] at h1
    refine h1.trans (le_of_eq ?_)
    rw [mul_one_div, eq_div_iff_mul_eq r0.ne' |>.2 rr |>.symm]
  · have up : ∑ n ∈ range N, 1 / (√(n + 1 : ℝ) + (n + 1) * g) ≤ 2 / g * Real.log (1 + √(N : ℝ) * g) := by
      have h1 : ∀ n ∈ range N, 1 / (√(n + 1 : ℝ) + (n + 1) * g) ≤ 2 / g * Real.log (1 + √((n + 1 : ℕ) : ℝ) * g) - 2 / g * Real.log (1 + √(n : ℝ) * g) := fun n _ => by
        push_cast
        have a0 : 0 ≤ √(n : ℝ) := Real.sqrt_nonneg _
        set a := √(n : ℝ) with ha
        have b0 : 0 < √(n + 1 : ℝ) := Real.sqrt_pos.2 (by positivity)
        have b2 : √(n + 1 : ℝ) * √(n + 1 : ℝ) = n + 1 := Real.mul_self_sqrt (by positivity)
        have s1 := step n
        set b := √(n + 1 : ℝ) with hb
        have A0 : 0 < 1 + a * g := by positivity
        have B0 : 0 < 1 + b * g := by positivity
        have l1 := Real.one_sub_inv_le_log_of_pos (show 0 < (1 + b * g) / (1 + a * g) by positivity)
        rw [Real.log_div B0.ne' A0.ne', inv_div] at l1
        have l2 : 1 - (1 + a * g) / (1 + b * g) = g * (b - a) / (1 + b * g) := by field_simp; ring
        rw [l2] at l1
        have l3 := mul_le_mul_of_nonneg_left l1 (by positivity : 0 ≤ 2 / g)
        rw [mul_sub (2 / g) (Real.log _)] at l3
        refine le_trans ?_ l3
        rw [← b2, show b + b * b * g = b * (1 + b * g) by ring, ← div_div]
        calc _ ≤ 2 * (b - a) / (1 + b * g) := by gcongr
          _ = _ := by field_simp
      refine (sum_le_sum h1).trans (le_of_eq ?_)
      rw [sum_range_sub (fun n : ℕ => 2 / g * Real.log (1 + √(n : ℝ) * g))]; simp
    have low : 1 / g * Real.log (1 + √(N : ℝ) * g) ≤ owed N g := by
      have h1 : ∀ j ∈ range N, 1 / g * Real.log (√(N : ℝ) + ((j + 1 : ℕ) : ℝ) * g) - 1 / g * Real.log (√(N : ℝ) + (j : ℝ) * g) ≤ 1 / (√(N : ℝ) + j * g) := fun j _ => by
        push_cast
        have A0 : 0 < √(N : ℝ) + j * g := by positivity
        have B0 : 0 < √(N : ℝ) + (j + 1) * g := by positivity
        have l1 := Real.log_le_sub_one_of_pos (show 0 < (√(N : ℝ) + (j + 1) * g) / (√(N : ℝ) + j * g) by positivity)
        rw [Real.log_div B0.ne' A0.ne'] at l1
        have l2 : (√(N : ℝ) + (j + 1) * g) / (√(N : ℝ) + j * g) - 1 = g / (√(N : ℝ) + j * g) := by field_simp; ring
        rw [l2] at l1
        have l3 := mul_le_mul_of_nonneg_left l1 (by positivity : 0 ≤ 1 / g)
        rw [mul_sub] at l3
        refine l3.trans (le_of_eq ?_); field_simp
      refine le_trans (le_of_eq ?_) (sum_le_sum h1)
      rw [sum_range_sub (fun j : ℕ => 1 / g * Real.log (√(N : ℝ) + (j : ℝ) * g)), ← mul_sub, ← Real.log_div (by positivity) (by simpa using r0.ne')]
      congr 2; simp only [Nat.cast_zero, zero_mul, add_zero]; rw [eq_div_iff r0.ne', add_mul, one_mul, mul_right_comm, rr]
    refine up.trans ?_
    have := mul_le_mul_of_nonneg_left low zero_le_two
    refine le_trans (le_of_eq ?_) this; ring
end Sums


/-! ### The direction least told -/

section Weakest
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y}

/-- The directions, of length one. -/
def round (k : Type*) [Fintype k] : Set (k → ℝ) := {y | y ⬝ᵥ y = 1}

lemma round_compact : IsCompact (round k) := by
  refine Metric.isCompact_of_isClosed_isBounded (isClosed_eq (by fun_prop) continuous_const) ((Metric.isBounded_closedBall (x := (0 : k → ℝ)) (r := 1)).subset fun y hy => ?_)
  rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg zero_le_one]
  intro i
  have h1 : y i * y i ≤ y ⬝ᵥ y := single_le_sum (f := fun i => y i * y i) (fun i _ => mul_self_nonneg _) (mem_univ i)
  rw [show y ⬝ᵥ y = 1 from hy] at h1
  rw [Real.norm_eq_abs]; exact abs_le_one_iff_mul_self_le_one.2 h1

lemma round_some [Nonempty k] : (round k).Nonempty := ⟨Pi.single (Classical.arbitrary k) 1, by simp [round]⟩

/-- What the best list for `w` tells along the direction it tells least of. -/
noncomputable def weakest (E : Linear k α O) (Y : ℝ) (L : ℕ) (w : k → ℝ) : ℝ := sInf ((fun y => shows E Y L (E.best L w) y) '' round k)

lemma shows_cont : Continuous fun x : (k → ℝ) × (k → ℝ) => shows E Y L (E.best L x.1) x.2 := by
  simp only [shows, told_form]
  have m1 : Continuous fun w : k → ℝ => E.best L w := by
    change Continuous fun w : k → ℝ => E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ w - E.q); fun_prop
  have m2 : ∀ l o, Continuous fun x : (k → ℝ) × (k → ℝ) => (E.body L).key l (E.best L x.1) o := fun l o =>
    continuous_const.add (Continuous.matrix_mulVec continuous_const (m1.comp continuous_fst))
  have m3 : ∀ o, Continuous fun x : (k → ℝ) × (k → ℝ) => ∑ l ∈ range L, ((E.body L).key l (E.best L x.1) o ⬝ᵥ x.2) ^ 2 := fun o =>
    continuous_finsetSum _ fun l _ => ((m2 l o).dotProduct continuous_snd).pow 2
  have m4 : ∀ o, Continuous fun x : (k → ℝ) × (k → ℝ) => E.p o * ((Y ^ 2)⁻¹ * ∑ l ∈ range L, ((E.body L).key l (E.best L x.1) o ⬝ᵥ x.2) ^ 2) := fun o => ((m3 o).const_mul _).const_mul _
  exact continuous_finsetSum _ fun o _ => m4 o

lemma low_cont (f : (k → ℝ) → (k → ℝ) → ℝ) (hf : Continuous (Function.uncurry f)) : Continuous fun w => sInf (f w '' round k) := round_compact.continuous_sInf hf

lemma weakest_cont : Continuous (weakest E Y L) := by
  have e : weakest E Y L = fun w => sInf ((fun y => shows E Y L (E.best L w) y) '' round k) := funext fun w => by rw [weakest]
  have s : Continuous (Function.uncurry fun w y : k → ℝ => shows E Y L (E.best L w) y) := by
    have := shows_cont (E := E) (Y := Y) (L := L)
    simpa only [Function.uncurry_def] using this
  rw [e]
  exact low_cont _ s

lemma weakest_is [Nonempty k] (w : k → ℝ) : ∃ y : k → ℝ, y ⬝ᵥ y = 1 ∧ shows E Y L (E.best L w) y = weakest E Y L w := by
  have c : Continuous fun y => shows E Y L (E.best L w) y := by
    have := (shows_cont (E := E) (Y := Y) (L := L)).comp (Continuous.prodMk_right w)
    simpa only [Function.comp_def] using this
  obtain ⟨y, hy, e⟩ := round_compact.exists_sInf_image_eq round_some c.continuousOn
  refine ⟨y, hy, ?_⟩
  rw [weakest, e]

lemma weakest_nn [Nonempty k] (w : k → ℝ) : 0 ≤ weakest E Y L w := by
  obtain ⟨y, _, e⟩ := weakest_is (E := E) (Y := Y) (L := L) w; rw [← e]; exact shows_nn _ _

lemma shows_smul (u : α → ℝ) (r : ℝ) (y : k → ℝ) : shows E Y L u (r • y) = r ^ 2 * shows E Y L u y := by
  simp only [shows, mul_sum, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
  exact Finset.sum_congr rfl fun o _ => by ring

lemma weakest_le (w : k → ℝ) {y : k → ℝ} (hy : y ⬝ᵥ y = 1) : weakest E Y L w ≤ shows E Y L (E.best L w) y :=
  csInf_le ⟨0, fun _ ⟨_, _, h⟩ => h ▸ shows_nn _ _⟩ ⟨y, hy, rfl⟩

lemma weakest_all (w y : k → ℝ) : weakest E Y L w * (y ⬝ᵥ y) ≤ shows E Y L (E.best L w) y := by
  rcases (self_nonneg' y).eq_or_lt with h | h
  · rw [← h, mul_zero]; exact shows_nn _ _
  · have h1 := weakest_le (E := E) (Y := Y) (L := L) w (y := (√(y ⬝ᵥ y))⁻¹ • y) (by
      simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul]; rw [← mul_assoc, ← mul_inv, Real.mul_self_sqrt h.le, inv_mul_cancel₀ h.ne'])
    rw [shows_smul, inv_pow, Real.sq_sqrt h.le, inv_mul_eq_div, le_div_iff₀ h] at h1; exact h1

/-- The same, but no more than one: what `by_shown` asks for. -/
noncomputable def least_told (E : Linear k α O) (Y : ℝ) (L : ℕ) (w : k → ℝ) : ℝ := min 1 (weakest E Y L w)

lemma told_nn [Nonempty k] (w : k → ℝ) : 0 ≤ least_told E Y L w := le_min zero_le_one (weakest_nn w)

lemma told_tells [Nonempty k] : Tells E Y L (least_told E Y L) := ⟨(continuous_const.min weakest_cont).measurable, told_nn, fun _ => min_le_left _ _,
  fun w y => (mul_le_mul_of_nonneg_right (min_le_right _ _) (self_nonneg' y)).trans (weakest_all w y)⟩

/-- What the best lists tell grows no faster than the square of the world. -/
lemma weakest_size [Nonempty k] : ∃ b : ℝ, 0 < b ∧ ∀ w, 1 + weakest E Y L w ≤ b * (1 + w ⬝ᵥ w) := by
  set S := ∑ i, E.bend L i ⬝ᵥ E.bend L i with hS
  have S0 : 0 ≤ S := sum_nonneg fun _ _ => self_nonneg' _
  obtain ⟨e, he⟩ := round_some (k := k)
  have he : e ⬝ᵥ e = 1 := he
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  set s := shows E Y L (E.best L 0) e with hs
  have s0 : 0 ≤ s := shows_nn _ _
  refine ⟨1 + 2 * s + 2 * reach E Y L * S, by positivity, fun w => ?_⟩
  have w0 := self_nonneg' w
  have h1 := (weakest_le (E := E) (Y := Y) (L := L) w he).trans (shows_near (E.best L 0) (E.best L w) e)
  have h2 : (E.best L w - E.best L 0) ⬝ᵥ E.H *ᵥ (E.best L w - E.best L 0) ≤ S * (w ⬝ᵥ w) := by
    have e1 : E.best L w - E.best L 0 = E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ w) := by rw [Linear.best, Linear.best, ← mulVec_sub, mulVec_zero]; congr 1; abel
    rw [e1, (undo E.pos _).1, dotProduct_comm, ← Linear.bend_sq, hS, sum_mul]
    exact sum_le_sum fun i _ => dot_sq _ _
  rw [he, mul_one] at h1
  have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 * reach E Y L)
  have h4 : 0 ≤ s * (w ⬝ᵥ w) := by positivity
  have h5 : 0 ≤ reach E Y L * S := by positivity
  nlinarith

/-! ### Any agent, in each world by the direction least told -/

/-- **From below, in every linear body whose acts reach every direction.** In each world a test along the direction of which the best list tells least, `weakest w`: no agent owes less than a number of the body and the start times `owed N (least_told w) / (1 + weakest w)`, in the mean. -/
theorem floor_weakest [Nonempty k] (hY : 0 < Y) {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) (h : H) :
    ∃ D : ℝ, 0 < D ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
      ∫⁻ w, M.bel h w * ENNReal.ofReal (owed N (least_told E Y L w) / (D * (1 + weakest E Y L w))) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  choose y y1 hy using fun w => weakest_is (E := E) (Y := Y) (L := L) w
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  set Tr := (M.C h)⁻¹.trace with hTr
  have T0 : 0 ≤ Tr := (M.pos h).inv.posSemidef.trace_nonneg
  set s : (k → ℝ) → ℝ := fun w => ∑ i, (E.bend L i ⬝ᵥ y w) ^ 2 with hs
  have sβ : ∀ w, β ≤ s w := fun w => by have := hb (y w); rwa [y1, mul_one] at this
  have s0 : ∀ w, 0 < s w := fun w => hβ.trans_le (sβ w)
  have sinv : ∀ w, (s w)⁻¹ ≤ β⁻¹ := fun w => inv_anti₀ hβ (sβ w)
  set z : (k → ℝ) → α → k → ℝ := fun w i => ((s w)⁻¹ * (E.bend L i ⬝ᵥ y w)) • y w with hz
  have sq1 : ∀ w (F : ℝ), ∑ i, ((s w)⁻¹ * (E.bend L i ⬝ᵥ y w)) ^ 2 * F = (s w)⁻¹ * F := fun w F => by
    simp only [mul_pow]; rw [← sum_mul, ← mul_sum]; change (s w)⁻¹ ^ 2 * s w * F = _; have := (s0 w).ne'; field_simp
  have z1 : ∀ w, stake E L (z w) = 1 := fun w => by
    simp only [stake, hz, dotProduct_smul, smul_eq_mul]
    have : ∀ i, (s w)⁻¹ * (E.bend L i ⬝ᵥ y w) * (E.bend L i ⬝ᵥ y w) = (s w)⁻¹ * (E.bend L i ⬝ᵥ y w) ^ 2 := fun i => by ring
    simp only [this]; rw [← mul_sum]; exact inv_mul_cancel₀ (s0 w).ne'
  have z2 : ∀ w, ∑ i, z w i ⬝ᵥ z w i ≤ β⁻¹ := fun w => by
    have : ∀ i, z w i ⬝ᵥ z w i = ((s w)⁻¹ * (E.bend L i ⬝ᵥ y w)) ^ 2 * 1 := fun i => by simp only [hz, dotProduct_smul, smul_dotProduct, smul_eq_mul, y1]; ring
    simp only [this]; rw [sq1, mul_one]; exact sinv w
  have z3 : ∀ w, along (M.C h)⁻¹ (z w) ≤ β⁻¹ * Tr := fun w => by
    have h1 := form_le_trace (M.pos h).inv (y w)
    rw [y1, mul_one] at h1
    have : ∀ i, z w i ⬝ᵥ (M.C h)⁻¹ *ᵥ z w i = ((s w)⁻¹ * (E.bend L i ⬝ᵥ y w)) ^ 2 * (y w ⬝ᵥ (M.C h)⁻¹ *ᵥ y w) := fun i => by simp only [hz, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
    simp only [along, this]; rw [sq1]
    exact mul_le_mul (sinv w) h1 (form_nonneg (M.pos h).inv _) (by positivity)
  have z4 : ∀ w, given_by E Y L w (z w) ≤ β⁻¹ * weakest E Y L w := fun w => by
    simp only [given_by, hz, shows_smul]; rw [sq1, hy]
    exact mul_le_mul_of_nonneg_right (sinv w) (weakest_nn w)
  set D₀ := 1 + β⁻¹ * Tr + 2 * β⁻¹ + 2 * reach E Y L * β⁻¹ with hD₀
  have b0 : 0 < β⁻¹ := by positivity
  have D1 : 1 ≤ D₀ := by have h1 : 0 ≤ β⁻¹ * Tr := by positivity
                         have h2 : 0 ≤ 2 * reach E Y L * β⁻¹ := by positivity
                         linarith
  refine ⟨4 * D₀, by linarith, fun N hN σ hσ => ?_⟩
  have n1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have rn : 1 ≤ √(N : ℝ) := Real.one_le_sqrt.2 n1
  have r2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt (by linarith)
  set Dn : (k → ℝ) → ℝ := fun w => D₀ * (1 + weakest E Y L w) with hDn
  have DD : ∀ w, D₀ ≤ Dn w := fun w => le_mul_of_one_le_right (by linarith) (by have := weakest_nn (E := E) (Y := Y) (L := L) w; linarith)
  have Dp : ∀ w, 0 < Dn w := fun w => by have := DD w; linarith
  set den : (k → ℝ) → ℕ → ℝ := fun w j => √(N : ℝ) + j * least_told E Y L w with hden
  have den1 : ∀ w j, √(N : ℝ) ≤ den w j := fun w j => le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) (told_nn w))
  have den0 : ∀ w j, 0 < den w j := fun w j => by have := den1 w j; linarith
  have key := by_probe (M := M) (E := E) (L := L) (N := N) hY hσ z (fun w m => 1 / Dn w * (1 / den w (N - 1 - m))) (fun w => ?_) h
  · have low : ∀ w, ENNReal.ofReal 2 * (M.bel h w * ENNReal.ofReal (owed N (least_told E Y L w) / (4 * D₀ * (1 + weakest E Y L w)))) ≤ M.bel h w * ENNReal.ofReal (∑ m ∈ range N, (1 / Dn w * (1 / den w (N - 1 - m)) * stake E L (z w) - 1 / 2 * (1 / Dn w * (1 / den w (N - 1 - m))) ^ 2 * (along (M.C h)⁻¹ (z w) + 2 * (N - 1 - m : ℕ) * given_by E Y L w (z w)))) := fun w => by
      rw [mul_left_comm, ← ENNReal.ofReal_mul zero_le_two]
      refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
      have g0 := weakest_nn (E := E) (Y := Y) (L := L) w
      have Dw := Dp w
      have e1 : 2 * (owed N (least_told E Y L w) / (4 * D₀ * (1 + weakest E Y L w))) = ∑ m ∈ range N, 1 / 2 * (1 / Dn w * (1 / den w (N - 1 - m))) := by
        rw [← mul_sum, ← mul_sum, sum_range_reflect (fun j => 1 / den w j) N]
        change _ = 1 / 2 * (1 / (D₀ * (1 + weakest E Y L w)) * owed N _)
        have : 0 < 1 + weakest E Y L w := by linarith
        field_simp; ring
      rw [e1]
      refine sum_le_sum fun m _ => ?_
      rw [z1, mul_one]
      set j := N - 1 - m
      have d0 := den0 w j
      have a1 : along (M.C h)⁻¹ (z w) + 2 * (j : ℝ) * given_by E Y L w (z w) ≤ Dn w * den w j := by
        have t0 := told_nn (E := E) (Y := Y) (L := L) w
        have b1 : weakest E Y L w ≤ (1 + weakest E Y L w) * least_told E Y L w := by
          rcases le_total 1 (weakest E Y L w) with c | c
          · rw [least_told, min_eq_left c]; linarith
          · rw [least_told, min_eq_right c]; nlinarith
        have j0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
        have b2 := mul_le_mul_of_nonneg_left ((z4 w).trans (mul_le_mul_of_nonneg_left b1 b0.le)) (by positivity : 0 ≤ 2 * (j : ℝ))
        have b3 : β⁻¹ * Tr ≤ (1 + weakest E Y L w) * (β⁻¹ * Tr) * √(N : ℝ) := by
          have p0 : 0 ≤ β⁻¹ * Tr := by positivity
          calc β⁻¹ * Tr ≤ (1 + weakest E Y L w) * (β⁻¹ * Tr) := le_mul_of_one_le_left p0 (by linarith)
            _ ≤ _ := le_mul_of_one_le_right (by positivity) rn
        have b4 : (1 + weakest E Y L w) * (β⁻¹ * Tr) * √(N : ℝ) + 2 * (j : ℝ) * (β⁻¹ * ((1 + weakest E Y L w) * least_told E Y L w)) ≤ Dn w * den w j := by
          simp only [hDn, hden, hD₀]
          have q1 : 0 ≤ (1 + weakest E Y L w) * √(N : ℝ) := by positivity
          have q2 : 0 ≤ (1 + weakest E Y L w) * (j * least_told E Y L w) := by positivity
          have q3 : 0 ≤ 1 + 2 * β⁻¹ + 2 * reach E Y L * β⁻¹ := by positivity
          have q4 : 0 ≤ 1 + β⁻¹ * Tr + 2 * reach E Y L * β⁻¹ := by positivity
          have q5 := mul_nonneg q3 q1
          have q6 := mul_nonneg q4 q2
          linarith
        have := z3 w
        linarith
      have t0 : 0 ≤ 1 / Dn w * (1 / den w j) := by positivity
      have a2 : (1 / Dn w * (1 / den w j)) * (Dn w * den w j) = 1 := by field_simp
      have a3 := mul_le_mul_of_nonneg_left a1 (by positivity : 0 ≤ 1 / 2 * (1 / Dn w * (1 / den w j)) ^ 2)
      have a4 : 1 / 2 * (1 / Dn w * (1 / den w j)) ^ 2 * (Dn w * den w j) = 1 / 2 * (1 / Dn w * (1 / den w j)) := by rw [sq, mul_assoc, mul_assoc, a2, mul_one]
      linarith
    have h5 := (lintegral_mono (μ := volume) low).trans key
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, show ENNReal.ofReal 2 = 2 by norm_num] at h5
    exact (ENNReal.mul_le_mul_iff_right (by norm_num) (by norm_num)).1 h5
  · have Dw := Dp w
    have a1 : ∑ m ∈ range N, (1 / Dn w * (1 / den w (N - 1 - m))) ^ 2 ≤ (1 / Dn w) ^ 2 := by
      calc _ ≤ ∑ _m ∈ range N, (1 / Dn w) ^ 2 * (1 / (N : ℝ)) := sum_le_sum fun m _ => by
            rw [mul_pow, _root_.one_div_pow, _root_.one_div_pow, ← r2]
            have := den1 w (N - 1 - m)
            gcongr
        _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]; field_simp
    have a2 : 2 * reach E Y L * ∑ i, z w i ⬝ᵥ z w i ≤ D₀ := by
      have := mul_le_mul_of_nonneg_left (z2 w) (by positivity : 0 ≤ 2 * reach E Y L)
      have h1 : 0 ≤ β⁻¹ * Tr := by positivity
      linarith
    have a3 : 0 ≤ ∑ i, z w i ⬝ᵥ z w i := sum_nonneg fun _ _ => self_nonneg' _
    refine (mul_le_mul a1 a2 (by positivity) (by positivity)).trans ?_
    rw [_root_.one_div_pow, one_div_mul_eq_div, div_le_one (by positivity)]
    have := DD w
    nlinarith
end Weakest


/-! ### Nearer worlds are told less -/

section Ray
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y}

/-- The way from `w₀`: the further a world is from it, the more its best list tells, along any direction. -/
def Grows (E : Linear k α O) (Y : ℝ) (L : ℕ) (w₀ : k → ℝ) : Prop := ∀ r : ℝ, 1 ≤ r → ∀ x y, shows E Y L (E.best L (w₀ + x)) y ≤ shows E Y L (E.best L (w₀ + r • x)) y

lemma told_grows [Nonempty k] {w₀ : k → ℝ} (G : Grows E Y L w₀) {r : ℝ} (hr : 1 ≤ r) (x : k → ℝ) : least_told E Y L (w₀ + x) ≤ least_told E Y L (w₀ + r • x) := by
  obtain ⟨y, y1, e⟩ := weakest_is (E := E) (Y := Y) (L := L) (w₀ + r • x)
  exact min_le_min_left _ (by rw [← e]; exact (weakest_le _ y1).trans (G r hr x y))

/-- To look at every world `r` times further out. -/
lemma stretch {r : ℝ} (hr : 0 < r) (f : (k → ℝ) → ℝ≥0∞) (hf : Measurable f) : ∫⁻ x, f x = ENNReal.ofReal (r ^ Fintype.card k) * ∫⁻ x, f (r • x) := by
  have h1 := Measure.map_addHaar_smul (volume : Measure (k → ℝ)) hr.ne'
  have h2 : ∫⁻ x, f (r • x) = ∫⁻ x, f x ∂(Measure.map (r • ·) volume) := (lintegral_map hf (by fun_prop)).symm
  rw [h2, h1, lintegral_smul_measure, smul_eq_mul, ← mul_assoc, Module.finrank_fintype_fun_eq_card, abs_of_nonneg (by positivity), ← ENNReal.ofReal_mul (by positivity), mul_inv_cancel₀ (by positivity), ENNReal.ofReal_one, one_mul]

lemma bell_stretch (lam r : ℝ) (x : k → ℝ) : bell lam (r • x) = bell (lam * r ^ 2) x := by
  simp only [bell, smul_dotProduct, dotProduct_smul, smul_eq_mul]; congr 1; ring

lemma bell_moved {lam : ℝ} (hl : 0 < lam) (w₀ x : k → ℝ) : bell lam (w₀ + x) ≤ Real.exp (lam * (w₀ ⬝ᵥ w₀)) * bell (lam / 2) x := by
  rw [bell, bell, ← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  have h1 : 1 / 2 * (x ⬝ᵥ x) - w₀ ⬝ᵥ w₀ ≤ (w₀ + x) ⬝ᵥ (w₀ + x) := by
    have := self_nonneg' (w₀ + w₀ + x)
    simp only [add_dotProduct, dotProduct_add, dotProduct_comm x w₀] at this ⊢; linarith
  have := mul_le_mul_of_nonneg_left h1 hl.le
  linarith

/-- The belief at the start is nowhere less than a narrow normal weight, even over the square of the world. -/
lemma belief_low (h : H) (w₀ : k → ℝ) (μ₀ : ℝ) : ∃ c μ : ℝ, 0 < c ∧ 0 < μ ∧ μ₀ ≤ μ ∧ ∀ x, ENNReal.ofReal (c * bell μ x * (1 + (w₀ + x) ⬝ᵥ (w₀ + x))) ≤ M.bel h (w₀ + x) := by
  set c := (√(2 * Real.pi) ^ Fintype.card k * √(M.C h).det)⁻¹ with hc
  have c0 : 0 < c := by have := (M.pos h).det_pos; positivity
  set T := (M.C h)⁻¹.trace
  have T0 : 0 ≤ T := (M.pos h).inv.posSemidef.trace_nonneg
  set m := M.mean h
  set A := 1 + 2 * (w₀ ⬝ᵥ w₀) with hA
  have w0 := self_nonneg' w₀
  have q0 := self_nonneg' (w₀ - m)
  have A1 : 1 ≤ A := by linarith
  refine ⟨c * Real.exp (-(T * ((w₀ - m) ⬝ᵥ (w₀ - m)))) / A, T + 2 + |μ₀|, by positivity, by positivity, by have := le_abs_self μ₀; linarith, fun x => ?_⟩
  have x0 := self_nonneg' x
  rw [Mind.bel]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [Belief.normalVec, ← hc]
  have h1 := form_le_trace (M.pos h).inv (w₀ + x - m)
  have h2 : (w₀ + x - m) ⬝ᵥ (w₀ + x - m) ≤ 2 * ((w₀ - m) ⬝ᵥ (w₀ - m)) + 2 * (x ⬝ᵥ x) := by
    have := self_nonneg' (w₀ - m - x)
    simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm x w₀, dotProduct_comm m w₀, dotProduct_comm x m] at this ⊢; linarith
  have h3 := mul_le_mul_of_nonneg_left h2 T0
  have h4 : 1 + (w₀ + x) ⬝ᵥ (w₀ + x) ≤ A * Real.exp (2 * (x ⬝ᵥ x)) := by
    have e1 := Real.add_one_le_exp (2 * (x ⬝ᵥ x))
    have := self_nonneg' (w₀ - x)
    have e2 : (w₀ + x) ⬝ᵥ (w₀ + x) ≤ 2 * (w₀ ⬝ᵥ w₀) + 2 * (x ⬝ᵥ x) := by simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm x w₀] at this ⊢; linarith
    have e3 := mul_le_mul_of_nonneg_left e1 (by linarith : 0 ≤ A)
    nlinarith
  calc _ = c * Real.exp (-(T * ((w₀ - m) ⬝ᵥ (w₀ - m)))) * bell (T + 2 + |μ₀|) x * ((1 + (w₀ + x) ⬝ᵥ (w₀ + x)) / A) := by ring
    _ ≤ c * Real.exp (-(T * ((w₀ - m) ⬝ᵥ (w₀ - m)))) * bell (T + 2 + |μ₀|) x * Real.exp (2 * (x ⬝ᵥ x)) := by
        have b0 : 0 ≤ bell (T + 2 + |μ₀|) x := (Real.exp_pos _).le
        have : (1 + (w₀ + x) ⬝ᵥ (w₀ + x)) / A ≤ Real.exp (2 * (x ⬝ᵥ x)) := by rw [div_le_iff₀ (by linarith)]; linarith
        gcongr
    _ = c * Real.exp (-(T * ((w₀ - m) ⬝ᵥ (w₀ - m))) + -(T + 2 + |μ₀|) * (x ⬝ᵥ x) + 2 * (x ⬝ᵥ x)) := by rw [bell, Real.exp_add, Real.exp_add]; ring
    _ ≤ _ := by
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) c0.le
        rw [Belief.energy]
        have := mul_nonneg (abs_nonneg μ₀) x0
        linarith

/-- **Within one factor of any agent, however long the life, in every linear body whose acts reach every direction and whose best lists tell more the further the world is from some `w₀`.** Nothing is asked of the way the paid places go: `Alike` isn't needed. `K` is of the body, the noise and the belief at the start. -/
theorem near_wide [Nonempty k] (hY : 0 < Y) {β : ℝ} (hβ : 0 < β) (hb : ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2) {w₀ : k → ℝ} (G : Grows E Y L w₀) (h : H) :
    ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
      ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  have hC₀ := (M.pos h).posSemidef
  obtain ⟨D, D0, hD⟩ := floor_weakest (M := M) hY hβ hb h
  obtain ⟨b, b0, hbs⟩ := weakest_size (E := E) (Y := Y) (L := L)
  obtain ⟨C, lb, C0, lb0, hC⟩ := thin_tail (E := E) (Y := Y) (L := L) (M := M) hC₀ h 0
  obtain ⟨c, μ, c0, μ0, hμ, hc⟩ := belief_low (M := M) h w₀ (lb / 2)
  set r := √(μ / (lb / 2)) with hr
  have r1 : 1 ≤ r := Real.one_le_sqrt.2 (by rw [le_div_iff₀ (by positivity), one_mul]; exact hμ)
  have rr : lb / 2 * r ^ 2 = μ := by rw [hr, Real.sq_sqrt (by positivity)]; field_simp
  set s := sure (E.bend L) (M.C h)⁻¹ with hs
  have s0 : 0 ≤ s := sure_nn h
  set B := 48 * big E Y L (M.C h) s ^ 4 with hB
  have B0 : 0 ≤ B := by positivity
  set g := least_told E Y L with hg
  have mg : Measurable g := told_tells.meas
  have mo : ∀ N, Measurable fun w => owed N (g w) := fun N => Finset.measurable_sum _ fun j _ => measurable_const.div ((mg.const_mul _).const_add _)
  -- what both are measured by
  set J : ℕ → ℝ≥0∞ := fun N => ∫⁻ x : k → ℝ, ENNReal.ofReal (bell μ x * owed N (g (w₀ + x))) with hJ
  set I := ∫⁻ x : k → ℝ, ENNReal.ofReal (bell μ x) with hI
  have I1 : I ≠ 0 := by
    have : (fun x : k → ℝ => ENNReal.ofReal (bell μ x)) = fun x => ENNReal.ofReal (bell μ x) := rfl
    intro h0
    rw [hI, lintegral_eq_zero_iff (bell_meas μ).ennreal_ofReal] at h0
    have h1 : ∀ᵐ x : k → ℝ, False := by
      filter_upwards [h0] with x hx
      exact (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne' hx
    rw [Filter.eventually_false_iff_eq_bot, ae_eq_bot] at h1
    exact (NeZero.ne (volume : Measure (k → ℝ))) h1
  obtain ⟨i, i0, hi⟩ := real_below I1
  -- the start is paid by the least of the sums
  have J1 : ∀ N, 0 < N → ENNReal.ofReal (i / 2) ≤ J N := fun N hN => by
    calc _ = ENNReal.ofReal (1 / 2) * ENNReal.ofReal i := by rw [← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring
      _ ≤ ENNReal.ofReal (1 / 2) * I := by gcongr
      _ = ∫⁻ x : k → ℝ, ENNReal.ofReal (1 / 2) * ENNReal.ofReal (bell μ x) := (lintegral_const_mul _ (bell_meas μ).ennreal_ofReal).symm
      _ ≤ _ := lintegral_mono fun x => by
        rw [← ENNReal.ofReal_mul (by norm_num), mul_comm]
        exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (owed_half hN (told_nn _) (min_le_left _ _)) (Real.exp_pos _).le)
  -- from above
  set U := 2 * (C * Real.exp (lb * (w₀ ⬝ᵥ w₀))) * r ^ Fintype.card k with hU
  have U0 : 0 < U := by have : 0 < r := by linarith
                        positivity
  have up : ∀ N, 0 < N → ∑ n ∈ range N, ∫⁻ w, M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g (n + 1) w) ≤ ENNReal.ofReal U * J N := fun N hN => by
    have r0 : 0 < r := by linarith
    have mt : ∀ n ∈ range N, Measurable fun w => M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g (n + 1) w) := fun n _ => (M.bel_meas h).mul (toll_meas told_tells _).ennreal_ofReal
    rw [← lintegral_finsetSum _ mt]
    set A := 2 * (C * Real.exp (lb * (w₀ ⬝ᵥ w₀))) with hA
    have A0 : 0 ≤ A := by positivity
    have each : ∀ w, ∑ n ∈ range N, M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g (n + 1) w) ≤ ENNReal.ofReal (2 * (C * bell lb w) * owed N (g w)) := fun w => by
      have g0 : 0 ≤ g w := told_nn w
      have o0 := owed_nn N g0
      rw [← Finset.mul_sum, ← ENNReal.ofReal_sum_of_nonneg fun n _ => by unfold toll; positivity]
      have e1 : ∑ n ∈ range N, toll E Y L (M.C h) g (n + 1) w ≤ bulk E Y L (M.C h) w ^ 2 * (2 * owed N (g w)) := by
        have := mul_le_mul_of_nonneg_left (same_sum N g0) (sq_nonneg (bulk E Y L (M.C h) w))
        rw [mul_sum] at this
        exact le_trans (le_of_eq (Finset.sum_congr rfl fun n _ => by rw [toll, mul_one_div])) this
      have e2 := hC w
      simp only [zero_mulVec, dotProduct_zero, add_zero, mul_one] at e2
      calc _ ≤ M.bel h w * (ENNReal.ofReal (bulk E Y L (M.C h) w ^ 2) * ENNReal.ofReal (2 * owed N (g w))) := by rw [← ENNReal.ofReal_mul (sq_nonneg _)]; gcongr
        _ ≤ ENNReal.ofReal (C * bell lb w) * ENNReal.ofReal (2 * owed N (g w)) := by rw [← mul_assoc]; gcongr
        _ = _ := by rw [← ENNReal.ofReal_mul (show 0 ≤ C * bell lb w from mul_nonneg C0.le (Real.exp_pos _).le)]; congr 1; ring
    set f : (k → ℝ) → ℝ≥0∞ := fun x => ENNReal.ofReal (A * bell (lb / 2) x * owed N (g (w₀ + x))) with hf
    have mf : Measurable f := (((bell_meas _).const_mul _).mul ((mo N).comp (measurable_const_add w₀))).ennreal_ofReal
    calc _ ≤ ∫⁻ w, ENNReal.ofReal (2 * (C * bell lb w) * owed N (g w)) := lintegral_mono each
      _ = ∫⁻ x, ENNReal.ofReal (2 * (C * bell lb (w₀ + x)) * owed N (g (w₀ + x))) := (lintegral_add_left_eq_self (fun w => ENNReal.ofReal (2 * (C * bell lb w) * owed N (g w))) w₀).symm
      _ ≤ ∫⁻ x, f x := lintegral_mono fun x => ENNReal.ofReal_le_ofReal (by
          have o0 := owed_nn N (told_nn (E := E) (Y := Y) (L := L) (w₀ + x))
          have := bell_moved lb0 w₀ x
          calc _ ≤ 2 * (C * (Real.exp (lb * (w₀ ⬝ᵥ w₀)) * bell (lb / 2) x)) * owed N (g (w₀ + x)) := by gcongr
            _ = _ := by rw [hA]; ring)
      _ = ENNReal.ofReal (r ^ Fintype.card k) * ∫⁻ x, f (r • x) := stretch r0 f mf
      _ ≤ ENNReal.ofReal (r ^ Fintype.card k) * ∫⁻ x, ENNReal.ofReal A * ENNReal.ofReal (bell μ x * owed N (g (w₀ + x))) := by
          refine mul_le_mul_right (lintegral_mono fun x => ?_) _
          rw [← ENNReal.ofReal_mul A0]
          refine ENNReal.ofReal_le_ofReal ?_
          rw [bell_stretch, rr, mul_assoc]
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (owed_anti hN (told_nn _) (told_grows G r1 x)) (Real.exp_pos _).le) A0
      _ = _ := by
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), mul_comm (r ^ _)]
  -- from below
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
  refine ⟨B * (s * (2 / i) + U) * (D * b / c) + 1, by positivity, fun N hN act ha hl σ hσ => (by_shown hY ha hl told_tells N h).trans ?_⟩
  have h1 : ENNReal.ofReal s ≤ ENNReal.ofReal (s * (2 / i)) * J N := by
    refine le_trans (le_of_eq ?_) (mul_le_mul_right (J1 N hN) _)
    rw [← ENNReal.ofReal_mul (by positivity)]; congr 1; field_simp
  calc _ ≤ ENNReal.ofReal B * (ENNReal.ofReal (s * (2 / i)) * J N + ENNReal.ofReal U * J N) := by gcongr; exact up N hN
    _ = ENNReal.ofReal (B * (s * (2 / i) + U) * (D * b / c)) * (ENNReal.ofReal (c / (D * b)) * J N) := by
        rw [← add_mul, ← ENNReal.ofReal_add (by positivity) U0.le, ← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul B0, ← ENNReal.ofReal_mul (by positivity)]
        congr 2; field_simp
    _ ≤ _ := mul_le_mul' (ENNReal.ofReal_le_ofReal (by linarith)) (low N σ hN hσ)
end Ray


/-! ### Which bodies -/

section Steady
variable {k α β O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype β] [DecidableEq β] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y} {w₀ : k → ℝ}

/-- How the best list goes with the world. -/
noncomputable def goes (E : Linear k α O) (L : ℕ) (x : k → ℝ) : α → ℝ := E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ x)

lemma best_goes (w x : k → ℝ) : E.best L (w + x) = E.best L w + goes E L x := by
  rw [Linear.best, Linear.best, goes, ← mulVec_add, mulVec_add]; congr 1; abel

lemma goes_smul (r : ℝ) (x : k → ℝ) : goes E L (r • x) = r • goes E L x := by simp only [goes, mulVec_smul]

/-- **Steady round `w₀`**: how the paid places go with the world doesn't hang on the kicks, and in the world `w₀` the best list leaves every paid place at nought in the mean. Nothing is asked of WHICH way each place goes. -/
structure Steady (E : Linear k α O) (L : ℕ) (w₀ : k → ℝ) : Prop where
  same : ∀ l ∈ range L, ∀ o o' x, E.Z l o *ᵥ goes E L x = E.Z l o' *ᵥ goes E L x
  calm : ∀ l ∈ range L, ∑ o, E.p o • (E.body L).key l (E.best L w₀) o = 0

lemma Steady.grows (S : Steady E L w₀) : Grows E Y L w₀ := fun r hr x y => by
  have ne : Nonempty O := by
    by_contra h; rw [not_nonempty_iff] at h; have := E.one; simp at this
  obtain ⟨o₀⟩ := ne
  have f : ∀ x, shows E Y L (E.best L (w₀ + x)) y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, (∑ o, E.p o * ((E.body L).key l (E.best L w₀) o ⬝ᵥ y) ^ 2 + (E.Z l o₀ *ᵥ goes E L x ⬝ᵥ y) ^ 2) := fun x => by
    simp only [shows, told_form]
    simp only [mul_left_comm (E.p _) (Y ^ 2)⁻¹]
    rw [← mul_sum]; congr 1
    simp only [mul_sum]; rw [sum_comm]
    refine Finset.sum_congr rfl fun l hl => ?_
    have c0 : ∑ o, E.p o * ((E.body L).key l (E.best L w₀) o ⬝ᵥ y) = 0 := by
      have := congrArg (· ⬝ᵥ y) (S.calm l hl)
      simpa only [sum_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct] using this
    set v := E.Z l o₀ *ᵥ goes E L x ⬝ᵥ y with hv
    have e1 : ∀ o, E.p o * ((E.body L).key l (E.best L (w₀ + x)) o ⬝ᵥ y) ^ 2 = E.p o * ((E.body L).key l (E.best L w₀) o ⬝ᵥ y) ^ 2 + 2 * v * (E.p o * ((E.body L).key l (E.best L w₀) o ⬝ᵥ y)) + E.p o * v ^ 2 := fun o => by
      have : (E.body L).key l (E.best L (w₀ + x)) o = (E.body L).key l (E.best L w₀) o + E.Z l o₀ *ᵥ goes E L x := by
        rw [best_goes, S.same l hl o₀ o x]
        change E.c l o + E.Z l o *ᵥ _ = E.c l o + E.Z l o *ᵥ _ + _
        rw [mulVec_add, add_assoc]
      rw [this, add_dotProduct, ← hv]; ring
    simp only [e1]
    rw [sum_add_distrib, sum_add_distrib, ← mul_sum, c0, mul_zero, add_zero, ← sum_mul, E.one, one_mul]
  rw [f, f]
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => add_le_add le_rfl ?_) (by positivity)
  rw [goes_smul, mulVec_smul, smul_dotProduct, smul_eq_mul, mul_pow]
  exact le_mul_of_one_le_left (sq_nonneg _) (one_le_pow₀ hr)

/-- The acts reach every direction. -/
def Reaches (E : Linear k α O) (L : ℕ) : Prop := ∀ y, (E.slope L)ᵀ *ᵥ y = 0 → y = 0

lemma Reaches.much [Nonempty k] (R : Reaches E L) : ∃ β : ℝ, 0 < β ∧ ∀ y, β * (y ⬝ᵥ y) ≤ ∑ i, (E.bend L i ⬝ᵥ y) ^ 2 := by
  have c : Continuous fun y : k → ℝ => ∑ i, (E.bend L i ⬝ᵥ y) ^ 2 := by fun_prop
  obtain ⟨y₀, h1, h2⟩ := round_compact.exists_isMinOn round_some c.continuousOn
  have p : 0 < ∑ i, (E.bend L i ⬝ᵥ y₀) ^ 2 := by
    have hne : (E.slope L)ᵀ *ᵥ y₀ ≠ 0 := fun h => by
      have h1 : y₀ ⬝ᵥ y₀ = 1 := h1
      rw [R y₀ h, zero_dotProduct] at h1; exact zero_ne_one h1
    rw [Linear.bend_sq]
    have := E.pos.inv.dotProduct_mulVec_pos hne; rwa [star_trivial] at this
  refine ⟨_, p, fun y => ?_⟩
  rcases (self_nonneg' y).eq_or_lt with h | h
  · rw [← h, mul_zero]; exact sum_nonneg fun _ _ => sq_nonneg _
  · have h3 := h2 (show (√(y ⬝ᵥ y))⁻¹ • y ∈ round k by
      change _ = _
      simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul]; rw [← mul_assoc, ← mul_inv, Real.mul_self_sqrt h.le, inv_mul_cancel₀ h.ne'])
    simp only [Set.mem_ofPred_eq, dotProduct_smul, smul_eq_mul, mul_pow] at h3
    rw [← mul_sum, inv_pow, Real.sq_sqrt h.le, inv_mul_eq_div, le_div_iff₀ h] at h3; exact h3

/-- **One agent, not told how long it lives, within one factor of any agent, in every steady body whose acts reach every direction.** -/
theorem one_steady [Nonempty k] (S : Steady E L w₀) (R : Reaches E L) (M : Mind k H Y) (hY : 0 < Y) : ∃ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) ∧ Least E M L act ∧ ∀ h, ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  obtain ⟨β, β0, hβ⟩ := R.much
  obtain ⟨i, hi⟩ : ∃ i, E.bend L i ≠ 0 := by
    by_contra! h0
    obtain ⟨e, he⟩ := round_some (k := k)
    have := hβ e
    rw [show e ⬝ᵥ e = 1 from he] at this
    simp [h0] at this; linarith
  obtain ⟨act, ha, hl⟩ := there_is E L M hY hi
  refine ⟨act, ha, hl, fun h => ?_⟩
  obtain ⟨K, K0, hK⟩ := near_wide (M := M) hY β0 hβ S.grows h
  exact ⟨K, K0, fun N hN σ hσ => hK N hN act ha hl σ hσ⟩

/-- `Alike` is a case of it. -/
theorem alike_steady (A : Alike E L) : Steady E L 0 ∧ Reaches E L := by
  have k0 : ∀ l ∈ range L, ∀ o, (E.body L).key l (E.best L 0) o = A.κ l o := fun l hl o => by rw [A.key l hl o, mulVec_zero, smul_zero, zero_add]
  have k1 : ∀ l ∈ range L, ∀ o x, E.Z l o *ᵥ goes E L x = A.ς l • A.Q *ᵥ x := fun l hl o x => by
    have h1 := A.key l hl o (0 + x)
    rw [best_goes] at h1
    change E.c l o + E.Z l o *ᵥ (E.best L 0 + goes E L x) = _ at h1
    rw [mulVec_add, ← add_assoc] at h1
    change (E.body L).key l (E.best L 0) o + _ = _ at h1
    rw [k0 l hl o, add_comm, zero_add] at h1
    exact add_right_cancel h1
  refine ⟨⟨fun l hl o o' x => by rw [k1 l hl, k1 l hl], fun l hl => ?_⟩, fun y hy => ?_⟩
  · simp only [k0 l hl]; exact A.calm l hl
  · by_contra hne
    have h1 := A.bends y
    rw [Linear.bend_sq, hy, zero_dotProduct] at h1
    have := A.pos.dotProduct_mulVec_pos hne; rw [star_trivial] at this
    exact (mul_pos A.a_pos this).ne h1

/-! ### Who answers the kicks -/

variable {at_ : O → α → β} {hat : ∀ b, ∃ o a, 0 < E.p o ∧ at_ o a = b} {g : O → α → ℝ}

/-- **Answers to the kicks keep a body steady**, if what the acts do doesn't hang on the kicks and what the kicks lay on the acts is nought in the mean. -/
theorem answers_steady (S : Steady E L w₀) (R : Reaches E L) {base : β → α} (hb : ∀ o a, base (at_ o a) = a) (hZ : ∀ l ∈ range L, ∀ o o', E.Z l o = E.Z l o') (hg : ∑ o, E.p o • g o = 0) :
    Steady (answered E at_ hat g) L w₀ ∧ Reaches (answered E at_ hat g) L := by
  set F := answered E at_ hat g with hF
  have hu := (Matrix.isUnit_iff_isUnit_det _).1 F.pos.isUnit
  have hu0 := (Matrix.isUnit_iff_isUnit_det _).1 E.pos.isUnit
  have FH : ∀ u, F.H *ᵥ u = ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.H *ᵥ (pick at_ o *ᵥ u))) := fun u => by
    change (∑ o, E.p o • ((pick at_ o)ᵀ * E.H * pick at_ o)) *ᵥ u = _
    rw [sum_mulVec]; refine sum_congr rfl fun o _ => ?_
    rw [smul_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]
  have Eslope : ∀ o, E.slope L = ∑ l ∈ range L, E.Z l o := fun o => by
    have : ∀ o', ∑ l ∈ range L, E.Z l o' = ∑ l ∈ range L, E.Z l o := fun o' => sum_congr rfl fun l hl => hZ l hl _ _
    simp only [Linear.slope, this]; rw [← Finset.sum_smul, E.one, one_smul]
  have Fslope : ∀ w, (F.slope L)ᵀ *ᵥ w = ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ ((E.slope L)ᵀ *ᵥ w)) := fun w => by
    have : F.slope L = ∑ o, E.p o • (E.slope L * pick at_ o) := by
      refine sum_congr rfl fun o _ => ?_
      rw [Eslope o, Matrix.sum_mul]; rfl
    rw [this, transpose_sum, sum_mulVec]; refine sum_congr rfl fun o _ => ?_
    rw [transpose_smul, smul_mulVec, transpose_mul, mulVec_mulVec]
  have flat_H : ∀ x, F.H *ᵥ (flat base *ᵥ x) = ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.H *ᵥ x)) := fun x => by rw [FH]; simp only [pick_flat hb]
  set r := -(F.H⁻¹ *ᵥ ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ g o)) with hr
  have best : ∀ w, F.best L w = flat base *ᵥ E.best L w + r := fun w => by
    have h1 : F.H *ᵥ (flat base *ᵥ E.best L w + r) = (F.slope L)ᵀ *ᵥ w - F.q := by
      rw [mulVec_add, flat_H, hr, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec, Fslope, Linear.best, mulVec_mulVec, mul_nonsing_inv _ hu0, one_mulVec]
      change _ = _ - ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.q + g o))
      simp only [mulVec_sub, mulVec_add, smul_sub, smul_add, sum_sub_distrib, sum_add_distrib]; abel
    rw [Linear.best, ← h1, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have flat_pick : ∀ (o : O) (x : α → ℝ), (flat base)ᵀ *ᵥ ((pick at_ o)ᵀ *ᵥ x) = x := fun o x => by
    have h1 : pick at_ o * flat base = 1 := by
      refine Matrix.ext fun a a' => ?_
      calc (pick at_ o * flat base) a a' = (pick at_ o *ᵥ fun b => flat base b a') a := rfl
        _ = (1 : Matrix α α ℝ) a a' := by rw [pick_vec]; exact congrArg (fun x => if x = a' then (1 : ℝ) else 0) (hb o a)
    rw [mulVec_mulVec, ← transpose_mul, h1, transpose_one, one_mulVec]
  have r_mean : ∑ o, E.p o • (pick at_ o *ᵥ r) = 0 := by
    have h1 : F.H *ᵥ r = -∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ g o) := by rw [hr, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
    have h2 := congrArg ((flat base)ᵀ *ᵥ ·) h1
    simp only [FH, mulVec_neg, mulVec_sum, mulVec_smul, flat_pick, hg, neg_zero] at h2
    have h3 : E.H *ᵥ ∑ o, E.p o • (pick at_ o *ᵥ r) = 0 := by rw [mulVec_sum]; simpa only [mulVec_smul] using h2
    have h4 := congrArg (E.H⁻¹ *ᵥ ·) h3
    simpa only [mulVec_mulVec, nonsing_inv_mul _ hu0, one_mulVec, mulVec_zero] using h4
  have way : ∀ x, goes F L x = flat base *ᵥ goes E L x := fun x => by
    have h1 := best_goes (E := F) (L := L) 0 x
    rw [best, best, best_goes, mulVec_add] at h1
    have h2 : flat base *ᵥ E.best L 0 + r + flat base *ᵥ goes E L x = flat base *ᵥ E.best L 0 + r + goes F L x := by rw [← h1]; abel
    exact (add_left_cancel h2).symm
  refine ⟨⟨fun l hl o o' x => ?_, fun l hl => ?_⟩, fun y hy => R y ?_⟩
  · change (E.Z l o * pick at_ o) *ᵥ _ = (E.Z l o' * pick at_ o') *ᵥ _
    rw [way, ← mulVec_mulVec, ← mulVec_mulVec, pick_flat hb, pick_flat hb, hZ l hl o o']
  · have e : ∀ o, (F.body L).key l (F.best L w₀) o = (E.body L).key l (E.best L w₀) o + E.Z l o *ᵥ (pick at_ o *ᵥ r) := fun o => by
      change E.c l o + (E.Z l o * pick at_ o) *ᵥ F.best L w₀ = E.c l o + E.Z l o *ᵥ E.best L w₀ + _
      rw [best, ← mulVec_mulVec, mulVec_add, mulVec_add, pick_flat hb, ← add_assoc]
    change ∑ o, E.p o • (F.body L).key l (F.best L w₀) o = 0
    simp only [e, smul_add, sum_add_distrib]
    rw [S.calm l hl, zero_add]
    by_cases hO : Nonempty O
    · obtain ⟨o₀⟩ := hO
      have : ∀ o, E.p o • E.Z l o *ᵥ (pick at_ o *ᵥ r) = E.Z l o₀ *ᵥ (E.p o • (pick at_ o *ᵥ r)) := fun o => by rw [mulVec_smul, hZ l hl o o₀]
      simp only [this]; rw [← mulVec_sum, r_mean, mulVec_zero]
    · rw [not_nonempty_iff] at hO; simp
  · rw [Fslope] at hy
    have h2 := congrArg ((flat base)ᵀ *ᵥ ·) hy
    simp only [mulVec_sum, mulVec_smul, flat_pick, mulVec_zero] at h2
    rwa [← Finset.sum_smul, E.one, one_smul] at h2
end Steady


/-! ### Linear moves, square costs on acts and places, kicks -/

section Moves
variable {k x i O H : Type*} [Fintype k] [DecidableEq k] [Fintype x] [DecidableEq x] [Fintype i] [DecidableEq i] [Fintype O] [MeasurableSpace H] {S L : ℕ} {Y : ℝ}

/-- The moves of the course `o`: `x (s + 1) = A x + B a + ξ s o`. -/
def inCourse (T : LinearEpisodes.Moves k x i) (ξ : ℕ → O → x → ℝ) (o : O) : LinearEpisodes.Moves k x i := { T with e := fun s => ξ s o }

lemma sway_same (T : LinearEpisodes.Moves k x i) (ξ : ℕ → O → x → ℝ) (o : O) : ∀ s, (inCourse T ξ o).swayed S s = T.swayed S s
  | 0 => rfl
  | s + 1 => by rw [LinearEpisodes.Moves.swayed, LinearEpisodes.Moves.swayed, sway_same T ξ o s]; rfl

lemma bent_same (T : LinearEpisodes.Moves k x i) (ξ : ℕ → O → x → ℝ) (o : O) : (inCourse T ξ o).bent S = T.bent S := by
  simp only [LinearEpisodes.Moves.bent, sway_same]; rfl

/-- An episode of `S` acts with kicks `ξ`, as a body that is linear in the list; its costs are the mean over the courses, for a list that answers nothing. -/
noncomputable def shaken (T : LinearEpisodes.Moves k x i) (S : ℕ) (p : O → ℝ) (nn : ∀ o, 0 ≤ p o) (one : ∑ o, p o = 1) (ξ : ℕ → O → x → ℝ) : Linear k (Fin S × i) O where
  p := p
  nn := nn
  one := one
  c l o := T.C l *ᵥ (inCourse T ξ o).drift l
  Z l _ := T.C l * T.swayed S l
  H := T.bent S
  pos := T.bent_pos
  q := ∑ o, p o • ((inCourse T ξ o).list S).q
  f := ∑ o, p o * ((inCourse T ξ o).list S).f

variable {T : LinearEpisodes.Moves k x i} {p : O → ℝ} {nn : ∀ o, 0 ≤ p o} {one : ∑ o, p o = 1} {ξ : ℕ → O → x → ℝ}

/-- It is that episode: the same places are paid, course by course … -/
theorem shaken_key (l : ℕ) (a : Fin S × i → ℝ) (o : O) : ((shaken T S p nn one ξ).body L).key l a o = T.C l *ᵥ (inCourse T ξ o).place a l := by
  rw [LinearEpisodes.Moves.place_is, sway_same, mulVec_add, mulVec_mulVec]; rfl

/-- … and it costs the mean over the courses of what each costs. -/
theorem shaken_fare (a : Fin S × i → ℝ) : ((shaken T S p nn one ξ).body L).fare a = ∑ o, p o * (inCourse T ξ o).cost S a := by
  simp only [← LinearEpisodes.Moves.list_fare]
  change 1 / 2 * (a ⬝ᵥ T.bent S *ᵥ a) + (∑ o, p o • ((inCourse T ξ o).list S).q) ⬝ᵥ a + ∑ o, p o * ((inCourse T ξ o).list S).f = ∑ o, p o * (1 / 2 * (a ⬝ᵥ (inCourse T ξ o).bent S *ᵥ a) + ((inCourse T ξ o).list S).q ⬝ᵥ a + ((inCourse T ξ o).list S).f)
  simp only [bent_same, mul_add, sum_add_distrib, ← sum_mul, one, one_mul, sum_dotProduct, smul_dotProduct, smul_eq_mul]

/-- With kicks of mean nought and a start at nought the way is at nought in the mean. -/
lemma drift_mean (h0 : T.x₀ = 0) (calm : ∀ s, ∑ o, p o • ξ s o = 0) : ∀ s, ∑ o, p o • (inCourse T ξ o).drift s = 0
  | 0 => by
    have : ∀ o, (inCourse T ξ o).drift 0 = 0 := fun o => h0
    simp [this]
  | s + 1 => by
    have : ∀ o, (inCourse T ξ o).drift (s + 1) = T.A s *ᵥ (inCourse T ξ o).drift s + ξ s o := fun o => rfl
    simp only [this, smul_add, sum_add_distrib, calm, ← mulVec_smul]
    rw [← mulVec_sum, drift_mean h0 calm s, mulVec_zero, add_zero]

lemma lay_mean (h0 : T.x₀ = 0) (calm : ∀ s, ∑ o, p o • ξ s o = 0) : ∑ o, p o • ((inCourse T ξ o).list S).q = 0 := by
  have : ∀ o, ((inCourse T ξ o).list S).q = ∑ s ∈ range (S + 1), (T.swayed S s)ᵀ *ᵥ (T.Q s *ᵥ (inCourse T ξ o).drift s) := fun o => by
    change ∑ s ∈ range (S + 1), ((inCourse T ξ o).swayed S s)ᵀ *ᵥ (T.Q s *ᵥ _) = _
    simp only [sway_same]
  simp only [this, smul_sum]; rw [sum_comm]
  refine Finset.sum_eq_zero fun s _ => ?_
  simp only [← mulVec_smul]
  rw [← mulVec_sum, ← mulVec_sum, drift_mean h0 calm, mulVec_zero, mulVec_zero]

lemma shaken_steady (h0 : T.x₀ = 0) (calm : ∀ s, ∑ o, p o • ξ s o = 0) : Steady (shaken T S p nn one ξ) L 0 := by
  refine ⟨fun l _ o o' x => rfl, fun l _ => ?_⟩
  have b : (shaken T S p nn one ξ).best L 0 = 0 := by
    rw [Linear.best, show (shaken T S p nn one ξ).q = 0 from lay_mean h0 calm]; simp
  have : ∀ o, ((shaken T S p nn one ξ).body L).key l ((shaken T S p nn one ξ).best L 0) o = T.C l *ᵥ (inCourse T ξ o).drift l := fun o => by
    rw [b]; change T.C l *ᵥ _ + (T.C l * T.swayed S l) *ᵥ 0 = _; rw [mulVec_zero, add_zero]
  change ∑ o, p o • ((shaken T S p nn one ξ).body L).key l _ o = 0
  simp only [this, ← mulVec_smul]
  rw [← mulVec_sum, drift_mean h0 calm, mulVec_zero]

/-- What the acts of an episode can do to the sum of the paid places. -/
def Reach (T : LinearEpisodes.Moves k x i) (S L : ℕ) : Prop := ∀ y, (∑ l ∈ range L, T.C l * T.swayed S l)ᵀ *ᵥ y = 0 → y = 0

lemma shaken_reaches (R : Reach T S L) : Reaches (shaken T S p nn one ξ) L := fun y hy => R y (by
  have : (shaken T S p nn one ξ).slope L = ∑ l ∈ range L, T.C l * T.swayed S l := by
    change ∑ o, p o • ∑ l ∈ range L, T.C l * T.swayed S l = _
    rw [← Finset.sum_smul, one, one_smul]
  rwa [this] at hy)

/-- **Any linear moves, any square costs on acts and on places, any paid sides of the place, kicks of mean nought, a start at nought**: one agent, not told `N`, within one factor of any agent, if the acts can move the sum of what is paid in every direction. Place and speed, both paid along the way, are such a body. -/
theorem one_moves [Nonempty k] (nn : ∀ o, 0 ≤ p o) (one : ∑ o, p o = 1) (h0 : T.x₀ = 0) (calm : ∀ s, ∑ o, p o • ξ s o = 0) (R : Reach T S L) (M : Mind k H Y) (hY : 0 < Y) :
    ∃ act : ℕ → H → Fin S × i → ℝ, (∀ n, Measurable (act n)) ∧ ∀ h, ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → Fin S × i → ℝ, (∀ n, Measurable (σ n)) →
      let E := shaken T S p nn one ξ
      ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  obtain ⟨act, ha, _, h⟩ := one_steady (shaken_steady (nn := nn) (one := one) (S := S) (L := L) h0 calm) (shaken_reaches R) M hY
  exact ⟨act, ha, h⟩

/-- **The same if agent and rivals answer the kicks**: the act `s` may hang on what is seen by then (`seen s o`), and the costs are those of the course as it is lived. -/
theorem one_moves_answered [Nonempty k] (nn : ∀ o, 0 ≤ p o) (one : ∑ o, p o = 1) {W : Fin S → Type*} [∀ s, Fintype (W s)] [∀ s, DecidableEq (W s)] (seen : ∀ s, O → W s) (met : ∀ s (x : W s), ∃ o, 0 < p o ∧ seen s o = x)
    (h0 : T.x₀ = 0) (calm : ∀ s, ∑ o, p o • ξ s o = 0) (R : Reach T S L) (M : Mind k H Y) (hY : 0 < Y) :
    ∃ F : Linear k ((Σ s, W s) × i) O, F.p = p ∧
      (∀ l u o, (F.body L).key l u o = T.C l *ᵥ (inCourse T ξ o).place (fun a : Fin S × i => u (⟨a.1, seen a.1 o⟩, a.2)) l) ∧
      (∀ u, (F.body L).fare u = ∑ o, p o * (inCourse T ξ o).cost S (fun a => u (⟨a.1, seen a.1 o⟩, a.2))) ∧
      ∃ act : ℕ → H → (Σ s, W s) × i → ℝ, (∀ n, Measurable (act n)) ∧ ∀ h, ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → (Σ s, W s) × i → ℝ, (∀ n, Measurable (σ n)) →
        ∫⁻ w, M.bel h w * (F.body L).lose M (F.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (F.body L).lose M (F.peak L) σ N w h := by
  have hat : ∀ b : (Σ s, W s) × i, ∃ (o : O) (a : Fin S × i), 0 < (shaken T S p nn one ξ).p o ∧ ((⟨a.1, seen a.1 o⟩ : Σ s, W s), a.2) = b := fun ⟨⟨s, x⟩, j⟩ => by
    obtain ⟨o, po, e⟩ := met s x
    exact ⟨o, (s, j), po, by simp [e]⟩
  set g : O → Fin S × i → ℝ := fun o => ((inCourse T ξ o).list S).q with hg
  have q0 : (shaken T S p nn one ξ).q = 0 := lay_mean h0 calm
  obtain ⟨St, Re⟩ := answers_steady (hat := hat) (g := g) (shaken_steady (nn := nn) (one := one) (S := S) (L := L) h0 calm) (shaken_reaches R) (base := fun b => (b.1.1, b.2)) (fun _ _ => rfl) (fun _ _ _ _ => rfl) (lay_mean h0 calm)
  obtain ⟨act, ha, _, h⟩ := one_steady St Re M hY
  refine ⟨_, rfl, fun l u o => ?_, fun u => ?_, act, ha, h⟩
  · rw [answered_key, shaken_key]
  · rw [answered_fare]
    simp only [← LinearEpisodes.Moves.list_fare]
    set v : O → Fin S × i → ℝ := fun o a => u (⟨a.1, seen a.1 o⟩, a.2)
    change ∑ o, p o * (1 / 2 * (v o ⬝ᵥ T.bent S *ᵥ v o) + (shaken T S p nn one ξ).q ⬝ᵥ v o + ∑ o, p o * ((inCourse T ξ o).list S).f + g o ⬝ᵥ v o) = ∑ o, p o * (1 / 2 * (v o ⬝ᵥ (inCourse T ξ o).bent S *ᵥ v o) + g o ⬝ᵥ v o + ((inCourse T ξ o).list S).f)
    simp only [bent_same, q0, zero_dotProduct, add_zero, mul_add, sum_add_distrib, ← sum_mul, one, one_mul]; ring
end Moves


/-! ### Place and speed, both paid -/

section Walk
variable {O : Type*} [Fintype O]

/-- One place and its speed; a push adds to the speed, the speed to the place, both are paid along the way. A push `a` costs `a² / 2`. -/
noncomputable def walk : LinearEpisodes.Moves (Fin 2) (Fin 2) Unit where
  A _ := of fun j j' => if j = 0 ∨ j' = 1 then 1 else 0
  B _ := of fun j _ => if j = 1 then 1 else 0
  e _ := 0
  x₀ := 0
  C _ := 1
  Q _ := 0
  R _ := 1
  hQ _ := .zero
  hR _ := PosDef.one

lemma walk_one : walk.swayed 2 1 = of fun j a => if j = 1 ∧ a.1 = 0 then 1 else 0 := by
  ext j ⟨a, u⟩
  fin_cases j <;> fin_cases a <;> simp [LinearEpisodes.Moves.swayed, walk, LinearEpisodes.Moves.pick, Matrix.mul_apply]

lemma walk_two : walk.swayed 2 2 = of fun j a => if j = 1 ∨ a.1 = 0 then 1 else 0 := by
  rw [LinearEpisodes.Moves.swayed, walk_one]
  ext j ⟨a, u⟩
  fin_cases j <;> fin_cases a <;> simp [walk, LinearEpisodes.Moves.pick, Matrix.mul_apply]

lemma walk_sum : ∑ l ∈ range 3, walk.C l * walk.swayed 2 l = of fun j a => if a.1 = 0 then (if j = 0 then 1 else 2) else (if j = 0 then 0 else 1) := by
  rw [sum_range_succ, sum_range_succ, sum_range_one, walk_one, walk_two]
  ext j ⟨a, u⟩
  fin_cases j <;> fin_cases a <;> simp [walk, LinearEpisodes.Moves.swayed]; norm_num

lemma walk_reach : Reach walk 2 3 := fun y hy => by
  rw [walk_sum] at hy
  have h0 := congrFun hy (0, ())
  have h1 := congrFun hy (1, ())
  simp [mulVec, dotProduct, Fin.sum_univ_two] at h0 h1
  ext j; fin_cases j
  · simp; linarith
  · simpa using h1

lemma walk_bent : walk.bent 2 = 1 := by
  ext ⟨a, u⟩ ⟨a', u'⟩
  fin_cases a <;> fin_cases a' <;> simp [LinearEpisodes.Moves.bent, walk, LinearEpisodes.Moves.pick, Matrix.mul_apply, Fin.sum_univ_two]

/-- How the best list of an `Alike` body goes. -/
lemma alike_way {k α : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] {L : ℕ} {E : Linear k α O} (A : Alike E L) (l : ℕ) (hl : l ∈ range L) (o : O) (x : k → ℝ) : E.Z l o *ᵥ goes E L x = A.ς l • A.Q *ᵥ x := by
  have h1 := A.key l hl o (0 + x)
  have h0 := A.key l hl o 0
  rw [best_goes] at h1
  change E.c l o + E.Z l o *ᵥ (E.best L 0 + goes E L x) = _ at h1
  change E.c l o + E.Z l o *ᵥ E.best L 0 = _ at h0
  rw [mulVec_zero, smul_zero, zero_add] at h0
  rw [mulVec_add, ← add_assoc, h0, zero_add, add_comm] at h1
  exact add_right_cancel h1

/-- **Place and speed, both paid along the way, are not `Alike`**, whatever the kicks: after one push only the speed is there. So `near_any` and `kicked_chain` don't speak of them; `one_moves` does (`walk_reach`). -/
theorem walk_not_alike {p : O → ℝ} {nn : ∀ o, 0 ≤ p o} {one : ∑ o, p o = 1} {ξ : ℕ → O → Fin 2 → ℝ} : IsEmpty (Alike (shaken walk 2 p nn one ξ) 3) := ⟨fun A => by
  have ne : Nonempty O := by
    by_contra h; rw [not_nonempty_iff] at h; simp at one
  obtain ⟨o⟩ := ne
  set E := shaken walk 2 p nn one ξ with hE
  have sl : E.slope 3 = ∑ l ∈ range 3, walk.C l * walk.swayed 2 l := by
    change ∑ o, p o • ∑ l ∈ range 3, walk.C l * walk.swayed 2 l = _
    rw [← Finset.sum_smul, one, one_smul]
  have h1 := alike_way A 1 (by simp) o ![1, 0]
  have hH : E.H = 1 := walk_bent
  rw [goes, hH, inv_one, one_mulVec, sl, walk_sum] at h1
  change (walk.C 1 * walk.swayed 2 1) *ᵥ _ = _ at h1
  rw [walk_one] at h1
  have a0 := congrFun h1 0
  have a1 := congrFun h1 1
  simp [walk, mulVec, dotProduct, Fin.sum_univ_two, Fintype.sum_prod_type] at a0 a1
  have q := A.pos.diag_pos (i := 0)
  rcases a0 with a0 | a0
  · rw [a0] at a1; simp at a1
  · exact q.ne' a0⟩
end Walk

/-! ### Nearly least isn't enough -/

section Near
variable {H : Type*} [MeasurableSpace H]

/-- Four keys, four acts, one place: an act of size `a` shows along its own direction only. -/
noncomputable def look : Linear (Fin 4) (Fin 4) Unit where
  p _ := 1
  nn _ := zero_le_one
  one := by simp
  c _ _ := 0
  Z _ _ := 1
  H := 1
  pos := PosDef.one
  q := 0
  f := 0

lemma look_slope : look.slope 1 = 1 := by simp [Linear.slope, look]
lemma look_bend (y : Fin 4 → ℝ) : ∑ i, (look.bend 1 i ⬝ᵥ y) ^ 2 = y ⬝ᵥ y := by
  rw [Linear.bend_sq, look_slope, transpose_one, one_mulVec, show look.H = 1 from rfl, inv_one, one_mulVec]
lemma look_all : ∑ i, look.bend 1 i ⬝ᵥ look.bend 1 i = 4 := by
  have h : ∀ i, look.bend 1 i ⬝ᵥ look.bend 1 i = ∑ j, (look.bend 1 i ⬝ᵥ Pi.single j 1) ^ 2 := fun i => by
    simp only [dotProduct_single, mul_one]; exact Finset.sum_congr rfl fun j _ => (sq _).symm
  simp only [h]; rw [sum_comm]; simp only [look_bend]; simp

/-- **A list within a quarter of the least that doesn't tell what `Told` asks.** The first episode, four keys known to `4`, noise one: a single list can show one direction only, so to do nothing at all is within a quarter of what isn't known of the least; and nothing is told. So `Told` is a demand of its own beside the quarter (`least_exact`: the very least meets it). -/
theorem near_not_told (M : Mind (Fin 4) H 1) (h : H) (hC : (M.C h)⁻¹ = (1 / 4 : ℝ) • 1) (hm : M.mean h = 0) :
    (∀ u, count_done (look.body 1) M (look.peak 1) (look.bend 1) 0 h 0 ≤ count_done (look.body 1) M (look.peak 1) (look.bend 1) 0 h u + sure (look.bend 1) (M.C h)⁻¹ / 4) ∧ ¬ Told look M 1 0 h 0 := by
  have b0 : look.best 1 0 = 0 := by rw [Linear.best]; simp [look]
  have inv : ((1 / 4 : ℝ) • (1 : Matrix (Fin 4) (Fin 4) ℝ))⁻¹ = (4 : ℝ) • 1 := Matrix.inv_eq_right_inv (by rw [smul_mul_smul_comm, Matrix.one_mul]; norm_num)
  have su : sure (look.bend 1) (M.C h)⁻¹ = 8 := by
    rw [PricedEpisodes.doubt, hC, inv]
    simp only [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
    rw [← mul_sum, look_all]; norm_num
  have t0 : ∀ o, (look.body 1).told 1 1 0 o = 0 := fun o => by
    simp [Body.told, Linear.body, look]
  have l0 : left_open (look.body 1) M (look.bend 1) h 0 = 8 := by
    rw [← su]; change ∑ o : Unit, 1 * (sure (look.bend 1) ((M.C h)⁻¹ + (look.body 1).told 1 1 0 o)) = _
    simp [t0]
  have pay0 : look.peak 1 0 - (look.body 1).pay 0 0 = 0 := by rw [Linear.peak, b0, sub_self]
  refine ⟨fun u => ?_, fun hT => ?_⟩
  · have lu : 6 ≤ left_open (look.body 1) M (look.bend 1) h u := by
      have e : left_open (look.body 1) M (look.bend 1) h u = sure (look.bend 1) ((M.C h)⁻¹ + (look.body 1).told 1 1 u ()) := by
        change ∑ o : Unit, 1 * (sure (look.bend 1) ((M.C h)⁻¹ + (look.body 1).told 1 1 u o)) = _
        simp
      rw [e]
      set b := look.bend 1 with hb
      -- strays that don't see `u`
      set v : Fin 4 → ℝ := (√(u ⬝ᵥ u))⁻¹ • u with hv
      have v1 : v ⬝ᵥ v ≤ 1 := by
        rcases (self_nonneg' u).eq_or_lt with h | h
        · rw [hv, ← h]; simp
        · simp only [hv, smul_dotProduct, dotProduct_smul, smul_eq_mul]; rw [← mul_assoc, ← mul_inv, Real.mul_self_sqrt h.le, inv_mul_cancel₀ h.ne']
      have uv : ∀ y : Fin 4 → ℝ, (y ⬝ᵥ v = 0) → y ⬝ᵥ u = 0 := fun y hy => by
        rcases (self_nonneg' u).eq_or_lt with h | h
        · rw [dotProduct_self_eq_zero.1 h.symm, dotProduct_zero]
        · simp only [hv, dotProduct_smul, smul_eq_mul, mul_eq_zero, inv_eq_zero] at hy
          exact hy.resolve_left (Real.sqrt_pos.2 h).ne'
      have vv : v ⬝ᵥ v = 1 ∨ v = 0 := by
        rcases (self_nonneg' u).eq_or_lt with h | h
        · right; rw [hv, ← h]; simp
        · left; simp only [hv, smul_dotProduct, dotProduct_smul, smul_eq_mul]; rw [← mul_assoc, ← mul_inv, Real.mul_self_sqrt h.le, inv_mul_cancel₀ h.ne']
      set z : Fin 4 → Fin 4 → ℝ := fun i => (4 : ℝ) • (b i - (b i ⬝ᵥ v) • v) with hz
      have zv : ∀ i, z i ⬝ᵥ v = 0 := fun i => by
        simp only [hz, smul_dotProduct, sub_dotProduct, smul_eq_mul]
        rcases vv with h | h
        · rw [h]; ring
        · rw [h]; simp
      have s1 : ∑ i, (b i ⬝ᵥ v) ^ 2 ≤ 1 := by rw [hb, look_bend]; exact v1
      have z1 : ∀ i, b i ⬝ᵥ z i = 4 * (b i ⬝ᵥ b i - (b i ⬝ᵥ v) ^ 2) := fun i => by
        simp only [hz, dotProduct_smul, dotProduct_sub, smul_eq_mul]; ring
      have z2 : ∀ i, z i ⬝ᵥ z i = 16 * (b i ⬝ᵥ b i - (b i ⬝ᵥ v) ^ 2) := fun i => by
        have : z i ⬝ᵥ z i = 4 * (z i ⬝ᵥ b i) := by
          conv_lhs => rw [hz]
          simp only [dotProduct_smul, dotProduct_sub, smul_eq_mul]
          have := zv i; simp only [hz] at this; rw [this]; simp only [hz]; ring
        rw [this, dotProduct_comm, z1]; ring
      have key := stake_le (E := look) (L := 1) (P := (M.C h)⁻¹ + (look.body 1).told 1 1 u ()) ((M.pos h).inv.add_posSemidef (told_psd _ _ _ _)) z 1
      have k1 : stake look 1 z = 4 * (4 - ∑ i, (b i ⬝ᵥ v) ^ 2) := by
        rw [stake]; change ∑ i, b i ⬝ᵥ z i = _
        simp only [z1]; rw [← mul_sum, sum_sub_distrib, look_all]
      have k2 : along ((M.C h)⁻¹ + (look.body 1).told 1 1 u ()) z = 4 * (4 - ∑ i, (b i ⬝ᵥ v) ^ 2) := by
        have : ∀ i, z i ⬝ᵥ ((M.C h)⁻¹ + (look.body 1).told 1 1 u ()) *ᵥ z i = 4 * (b i ⬝ᵥ b i - (b i ⬝ᵥ v) ^ 2) := fun i => by
          rw [add_mulVec, dotProduct_add, told_form, hC, smul_mulVec, one_mulVec, dotProduct_smul, z2]
          have : (look.body 1).key 0 u () = u := by simp [Linear.body, look]
          rw [sum_range_one, this, dotProduct_comm u, uv _ (zv i)]; simp; ring
        rw [along]; simp only [this]; rw [← mul_sum, sum_sub_distrib, look_all]
      rw [k1, k2] at key
      linarith
    have := look.loses_square (L := 1) 0 u
    have h2 : 0 ≤ look.peak 1 0 - (look.body 1).pay 0 u := by rw [this]; exact mul_nonneg (by norm_num) (form_nonneg look.pos _)
    rw [count_done, count_done, hm, pay0, l0, su]; push_cast; linarith
  · rw [Told, l0, su, hm] at hT
    have c0 : bestCost look 1 0 = 0 := by rw [bestCost, b0]; simp
    have k0 : kickSize look 1 1 (M.C h) = 0 := by simp [kickSize, look]
    rw [c0, k0] at hT
    have r : √((1 : ℕ) / 8 : ℝ) ≤ 36 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
    have sz : size (Fin 4) 1 1 ≤ 144 / 100 := by rw [size, Fintype.card_fin]; push_cast at r ⊢; linarith
    simp only [Nat.cast_zero, zero_add, Real.sqrt_one, sub_self, mul_zero, add_zero, div_one] at hT
    linarith
end Near

end Checks
end LinearKicks
end Bamdp

#print axioms Bamdp.LinearKicks.Checks.same_sum
#print axioms Bamdp.LinearKicks.Checks.floor_weakest
#print axioms Bamdp.LinearKicks.Checks.near_wide
#print axioms Bamdp.LinearKicks.Checks.one_steady
#print axioms Bamdp.LinearKicks.Checks.alike_steady
#print axioms Bamdp.LinearKicks.Checks.answers_steady
#print axioms Bamdp.LinearKicks.Checks.shaken_key
#print axioms Bamdp.LinearKicks.Checks.shaken_fare
#print axioms Bamdp.LinearKicks.Checks.one_moves
#print axioms Bamdp.LinearKicks.Checks.one_moves_answered
#print axioms Bamdp.LinearKicks.Checks.walk_reach
#print axioms Bamdp.LinearKicks.Checks.walk_not_alike
#print axioms Bamdp.LinearKicks.Checks.near_not_told

