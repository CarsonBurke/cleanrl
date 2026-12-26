import BamdpFullBelief

/-!
# A reading of `BamdpFullBelief`

* **The cheap agent has the same bound** (`cheap_any`, `cheap_direction`). `full` looks through `3^d` strays and `(N + 1)^d` plans with the whole of `C`. `cheap` reads only the diagonal of `C`: in each direction by itself it takes the best number of strays yet to come, out of `N + 1`, and if that isn't 0 it goes to a side by lot. Same factor `12 K + K³`, same constant, same numbers.
* **`lack` is the whole loss in pay** (`paid`): with normal chance, in every world, what an agent of bounded acts earns is what who is told earns, less its `toll` by `lack`.
* **The demands can be met where the bound says something** (`body`, `rest`): a million acts, `m` circles, none kicked, spread 1, `Y = 9 √m`: at most `63006 m √m` against `1000000 m` for doing nothing.
* `held`: the mean that is acted on has more wrong than `C` says, by how far it was moved into bounds.
* `eager_worse`: the simple price pays any factor more than certainty loses, where living shows enough. A sum of numbers in one direction, not a `toll`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace FullBelief
namespace Checks
open NearBestMoves OnePrice LinearBody Gaussian

variable {m : ℕ} {D : Law m} {s δ R L S : Fin m → ℝ} {Y : ℝ}

/-! ### One direction by the diagonal -/

section Alone
variable {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ}

lemma single_nn {x : ℝ} (hx : 0 ≤ x) (j i : Fin m × Bool) : 0 ≤ (Pi.single j x : Vec m) i := by
  rcases eq_or_ne i j with rfl | h
  · simpa using hx
  · simp [h]

lemma diag_pos (hC : C.PosDef) (j) : 0 < C j j := by
  rw [entry C j]; exact (by simpa using hC.dotProduct_mulVec_pos (x := (Pi.single j 1 : Vec m)) (by intro hh; simpa using congrFun hh j))

/-- What is told of one direction by itself takes from it as if it stood alone. -/
lemma look_one (hC : C.PosDef) (j) {x : ℝ} (hx : 0 ≤ x) : look C (Pi.single j x) j j = 1 / (1 / C j j + x) := by
  have hE := single_nn hx j
  have hL := look_pos hC hE
  have hj := diag_pos hC j
  have h1 : look C (Pi.single j x) * (C⁻¹ + diagonal (Pi.single j x)) = 1 := by
    rw [← look_inv hC hE]; exact Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hL.isUnit)
  have h2 : look C (Pi.single j x) * (1 + diagonal (Pi.single j x) * C) = C := by
    have h3 := congrArg (· * C) h1
    simp only [Matrix.mul_assoc, Matrix.add_mul, one_mul, Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit)] at h3
    exact h3
  have h4 := congrFun (congrFun h2 j) j
  rw [Matrix.mul_add, Matrix.mul_one, Matrix.add_apply, Matrix.mul_apply, sum_eq_single j (fun i _ hi => by rw [diagonal_mul, Pi.single_eq_of_ne hi]; ring) (by simp), diagonal_mul, Pi.single_eq_same] at h4
  have h5 : 0 < 1 / C j j + x := by positivity
  rw [eq_div_iff h5.ne']; field_simp; linarith

/-- **What a plan for one direction foresees, it foresees by the diagonal alone**: an act that goes to either side leaves no more, in the mean over the lots and the kicks. -/
lemma alone_told (hY : 0 < Y) (hs : ∀ i, 0 ≤ s i) (hC : C.PosDef) {p b : Vec m} (hb : ∀ j, 0 ≤ b j)
    (hz : ∀ η ε, lands δ (p + aside b η) ε ⬝ᵥ C *ᵥ lands δ (p + aside b η) ε ≤ Y ^ 2) (j : Fin m × Bool) : ∀ n J {x : ℝ}, 0 ≤ x →
    toss (fun η => toss fun ε => one D s δ Y j.1 n J (Y ^ 2 * (1 / Belief.stepP (Y ^ 2) (lands δ (p + aside b η) ε) C j j + x))) ≤ one D s δ Y j.1 n J (Y ^ 2 * (1 / C j j + (x + (δ j.1 ^ 2 + b j) / (2 * Y ^ 2))))
  | 0, _, _, _ => by simp [one, toss_const]
  | n + 1, J, x, hx => by
    have hY2 : 0 < Y ^ 2 := by positivity
    have hj := hb j
    have hi : (0:ℝ) ≤ if 0 < J then s j.1 else 0 := by have := hs j.1; split_ifs <;> simp [*]
    have h1 := alone_told hY hs hC hb hz j n (J - 1) (x := x + (δ j.1 ^ 2 + if 0 < J then s j.1 else 0) / (2 * Y ^ 2)) (by positivity)
    have key : ∀ {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ}, C.PosDef → ∀ {x : ℝ}, 0 ≤ x → Y ^ 2 / (Y ^ 2 * (1 / C j j + x)) = look C (Pi.single j x) j j := fun hC x hx => by
      rw [look_one hC j hx, div_mul_eq_div_div, div_self hY2.ne']
    have hP : ∀ c : ℝ, Y ^ 2 * (c + x) + (δ j.1 ^ 2 + if 0 < J then s j.1 else 0) / 2 = Y ^ 2 * (c + (x + (δ j.1 ^ 2 + if 0 < J then s j.1 else 0) / (2 * Y ^ 2))) := fun c => by field_simp; ring
    simp only [one, hP, key (Belief.stepP_posDef hY2 hC) hx, toss_add, toss_mul, toss_const]
    refine add_le_add (add_le_add_right (mul_le_mul_of_nonneg_left ?_ (D.cares_nonneg _ _)) _) (h1.trans_eq ?_)
    · rw [key hC (by positivity)]
      refine (told_apart hY hC (single_nn hx j) hb hz j).trans ?_
      have e : (fun i : Fin m × Bool => (Pi.single j x : Vec m) i + (δ i.1 ^ 2 + b i) / (2 * Y ^ 2)) = fun i => (Pi.single j (x + (δ j.1 ^ 2 + b j) / (2 * Y ^ 2)) : Vec m) i + if i = j then 0 else (δ i.1 ^ 2 + b i) / (2 * Y ^ 2) := by
        funext i
        rcases eq_or_ne i j with rfl | h
        · simp
        · simp [h]
      have h0 : 0 ≤ x + (δ j.1 ^ 2 + b j) / (2 * Y ^ 2) := by positivity
      rw [e, ← look_look hC (single_nn h0 j), entry (look (look C _) _) j, entry (look C _) j]
      exact look_le (look_pos hC (single_nn h0 j)) (fun i => by have := hb i; split_ifs <;> positivity) _
    · congr 1; field_simp; ring
end Alone

/-! ### The cheap agent -/

section Cheap
variable {H : Type*} [MeasurableSpace H]

/-- What is yet lost, direction by direction, each by its best number of strays yet to come. -/
noncomputable def apart (D : Law m) (s δ : Fin m → ℝ) (Y : ℝ) (N n : ℕ) (C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ) : ℝ :=
  ∑ j, univ.inf' univ_nonempty fun J : Fin (N + 1) => one D s δ Y j.1 n J (Y ^ 2 / C j j)

variable (M : Memory m (Fin m × Bool → Bool) H Y)

/-- The best number of strays yet to come in direction `j`, with `n` acts left after this one. -/
noncomputable def count (D : Law m) (s δ : Fin m → ℝ) (N n : ℕ) (j : Fin m × Bool) : H → Fin (N + 1) :=
  least fun h (J : Fin (N + 1)) => one D s δ Y j.1 (n + 1) J (Y ^ 2 / M.C h j j)

/-- How far to either side it goes, squared. -/
noncomputable def width (D : Law m) (s δ : Fin m → ℝ) (N n : ℕ) (h : H) : Vec m := fun j => if 0 < (count M D s δ N n j h : ℕ) then s j.1 else 0

/-- **The cheap agent**: to where the held mean says is best, and `√s` to a side by lot in each direction in which strays are yet worth their cost. -/
noncomputable def cheap (D : Law m) (s δ R : Fin m → ℝ) (N : ℕ) : ℕ → H → (Fin m × Bool → Bool) → Vec m := fun n h η => aim M D R n h + aside (width M D s δ N n h) η

lemma one_meas (i) : ∀ n J, Measurable fun P => one D s δ Y i n J P
  | 0, _ => measurable_const
  | n + 1, J => ((((measurable_const.div measurable_id).const_mul _).const_add _)).add ((one_meas i n (J - 1)).comp (measurable_id.add_const _))

lemma diag_meas (j : Fin m × Bool) : Measurable fun h => Y ^ 2 / M.C h j j := measurable_const.div (meas_entry M.mC j j)

lemma count_ok (N n j) : (∀ V : Fin (N + 1) → ℝ, Measurable fun h => V (count M D s δ N n j h)) ∧ ∀ h (J : Fin (N + 1)), one D s δ Y j.1 (n + 1) (count M D s δ N n j h) (Y ^ 2 / M.C h j j) ≤ one D s δ Y j.1 (n + 1) J (Y ^ 2 / M.C h j j) := by
  have hm : ∀ J : Fin (N + 1), Measurable fun h => one D s δ Y j.1 (n + 1) J (Y ^ 2 / M.C h j j) := fun J => (one_meas (D := D) (s := s) (δ := δ) (Y := Y) j.1 (n + 1) J).comp (diag_meas M j)
  have e : count M D s δ N n j = (least_ex hm).choose := dite_eq_left hm
  have h1 := (least_ex hm).choose_spec
  rw [← e] at h1
  exact h1

lemma cheap_meas (N n l) : Measurable fun h => cheap M D s δ R N n h l :=
  (aim_meas M n).add (Measurable.of_eval fun j => (count_ok M N n j).1 fun J => √(if 0 < (J : ℕ) then s j.1 else 0) * sgn (l j))

lemma apart_meas (N n) : Measurable fun C => apart D s δ Y N n C := by
  refine Finset.measurable_sum _ fun j _ => ?_
  have : (fun C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ => univ.inf' univ_nonempty fun J : Fin (N + 1) => one D s δ Y j.1 n J (Y ^ 2 / C j j)) = univ.inf' univ_nonempty fun (J : Fin (N + 1)) C => one D s δ Y j.1 n J (Y ^ 2 / C j j) := by
    funext C; rw [Finset.inf'_apply]
  rw [this]
  exact Finset.inf'_induction _ _ (fun _ hf _ hg => hf.inf hg) fun J _ => (one_meas j.1 _ _).comp (measurable_const.div (meas_entry measurable_id j j))

lemma one_nonneg (hs : ∀ i, 0 ≤ s i) (i) : ∀ n J {P : ℝ}, 0 ≤ P → 0 ≤ one D s δ Y i n J P
  | 0, _, _, _ => le_rfl
  | n + 1, J, P, hP => by
    have hi : (0:ℝ) ≤ if 0 < J then s i else 0 := by have := hs i; split_ifs <;> simp [*]
    have := one_nonneg hs i n (J - 1) (P := P + (δ i ^ 2 + if 0 < J then s i else 0) / 2) (by positivity)
    have := D.toil_nonneg i n; have := D.cares_nonneg i n
    rw [one]; positivity

lemma apart_nonneg (hs : ∀ i, 0 ≤ s i) {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hC : C.PosDef) (N n) : 0 ≤ apart D s δ Y N n C :=
  sum_nonneg fun j _ => Finset.le_inf' _ _ fun _ _ => one_nonneg hs j.1 n _ (by have := diag_pos hC j; positivity)

/-- **What the cheap agent loses is no more than the best plans foresee, each by the diagonal alone.** -/
theorem cheap_loses (hY : 0 < Y) (hR : Room D s δ R L) (N) : ∀ n h, Fit M L h → ∫⁻ w, M.bel h w * M.toll δ (lack M D) (cheap M D s δ R N) n w h ≤ ENNReal.ofReal (apart D s δ Y N n (M.C h)) + ∫⁻ w, M.bel h w * beyond D R n w
  | 0, h, _ => by simp [Memory.toll]
  | n + 1, h, hf => by
    have hY2 : 0 < Y ^ 2 := by positivity
    have hσ : ∀ n l, Measurable fun h => cheap M D s δ R N n h l := fun n l => cheap_meas M N n l
    have hs := fun i => (hR i).1.1.2
    set b := width M D s δ N n h with hbd
    have hb0 : ∀ j, 0 ≤ b j := fun j => by rw [hbd, width]; split_ifs; exacts [hs j.1, le_rfl]
    have hbs : ∀ j, b j ≤ s j.1 := fun j => by rw [hbd, width]; split_ifs; exacts [le_rfl, hs j.1]
    have h3 : ∀ l, cheap M D s δ R N n h l = aim M D R n h + aside b l := fun _ => rfl
    have hin : ∀ l ε j, |lands δ (aim M D R n h + aside b l) ε j| ≤ L j.1 := fun l => lands_in M hR n hf.1 fun j =>
      (Real.sqrt_le_sqrt ((aside_sq hb0 l j).le.trans (hbs j))).trans' (by rw [Real.sqrt_sq_eq_abs])
    have my : Measurable fun h' => ENNReal.ofReal (apart D s δ Y N n (M.C h')) := ((apart_meas N n).comp M.mC).ennreal_ofReal
    have mf : Measurable fun p : Vec m × H => ENNReal.ofReal (apart D s δ Y N n (M.C p.2)) + beyond D R n p.1 := (my.comp measurable_snd).add ((beyond_meas n).comp measurable_fst)
    have hz : ∀ l ε, 0 ≤ apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h)) := fun l ε => apart_nonneg hs (Belief.stepP_posDef hY2 (M.pos h)) _ _
    have h5 : ∀ l, ∫⁻ w, M.bel h w * M.go δ (M.toll δ (lack M D) (cheap M D s δ R N) n) w h l (aim M D R n h + aside b l) ≤ ENNReal.ofReal (toss fun ε => apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h))) + ∫⁻ w, M.bel h w * beyond D R n w := fun l => by
      refine (M.onward hY (M.toll_meas (lack_plain M) hσ n) (g := fun w h' => ENNReal.ofReal (apart D s δ Y N n (M.C h')) + beyond D R n w) mf h l _ fun ε y => ?_).trans_eq ?_
      · have hf' : Fit M L (M.nx h l (lands δ (aim M D R n h + aside b l) ε) y) := ⟨fun j => by rw [M.place_nx]; exact hin l ε j, fun z hz => by rw [M.C_nx]; exact (step_form_le hY2 (M.pos h) z).trans (hf.2 z hz)⟩
        refine (cheap_loses hY hR N n _ hf').trans_eq ?_
        simp only [mul_add]
        rw [lintegral_add_left ((M.bel_meas _).mul_const _), lintegral_mul_const _ (M.bel_meas _), M.bel_one, one_mul]
      · have h6 : ∀ w, M.go δ (fun w h' => ENNReal.ofReal (apart D s δ Y N n (M.C h')) + beyond D R n w) w h l (aim M D R n h + aside b l) = ENNReal.ofReal (toss fun ε => apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h))) + beyond D R n w := fun w => by
          rw [M.go_still hY w h l _ (F := fun ε => ENNReal.ofReal (apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h))) + beyond D R n w) fun ε y => by rw [M.C_nx], mid_add, mid_const, mid_toss (hz l)]
        simp only [h6, mul_add]
        rw [lintegral_add_left ((M.bel_meas _).mul_const _), lintegral_mul_const _ (M.bel_meas _), M.bel_one, one_mul]
    rw [M.toll_mean (lack_plain M) hσ]
    simp only [h3]
    refine (mid_mono fun l => add_le_add (act_lacks M hY (fun i => (hR i).1.2) n h (aside b l)) (h5 l)).trans ?_
    simp only [aside_sq hb0]
    simp only [mid_add, mid_const]
    rw [mid_toss fun l => toss_nonneg (hz l)]
    have h7 : ∫⁻ w, M.bel h w * beyond D R (n + 1) w = (∫⁻ w, M.bel h w * far D R n w) + ∫⁻ w, M.bel h w * beyond D R n w := by
      simp only [beyond, mul_add]; exact lintegral_add_left ((M.bel_meas h).mul (far_meas n)) _
    have hc : ∀ j : Fin m × Bool, 0 ≤ M.C h j j := fun j => diag_nn (M.pos h) j
    have h8 : 0 ≤ 2 * ∑ j, D.toil j.1 n * b j + ∑ j, D.cares j.1 n * M.C h j j := add_nonneg (mul_nonneg zero_le_two (sum_nonneg fun j _ => mul_nonneg (D.toil_nonneg _ _) (hb0 j))) (sum_nonneg fun j _ => mul_nonneg (D.cares_nonneg _ _) (hc j))
    have h9 : 2 * ∑ j, D.toil j.1 n * b j + ∑ j, D.cares j.1 n * M.C h j j + (toss fun l => toss fun ε => apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h))) ≤ apart D s δ Y N (n + 1) (M.C h) := by
      have t1 : (toss fun l => toss fun ε => apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h))) ≤ ∑ j, one D s δ Y j.1 n (count M D s δ N n j h - 1) (Y ^ 2 / M.C h j j + (δ j.1 ^ 2 + b j) / 2) := by
        have t2 : ∀ l ε, apart D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h)) ≤ ∑ j, one D s δ Y j.1 n (count M D s δ N n j h - 1) (Y ^ 2 * (1 / Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b l) ε) (M.C h) j j + 0)) := fun l ε =>
          sum_le_sum fun j _ => (Finset.inf'_le _ (mem_univ (⟨(count M D s δ N n j h : ℕ) - 1, by have := (count M D s δ N n j h).2; omega⟩ : Fin (N + 1)))).trans_eq (by rw [add_zero, mul_one_div])
        refine (toss_le fun l => toss_le (t2 l)).trans ?_
        simp only [toss_sum]
        refine sum_le_sum fun j _ => (alone_told hY hs (M.pos h) hb0 (fun l ε => hf.2 _ (hin l ε)) j n _ le_rfl).trans_eq ?_
        congr 1; field_simp; ring
      have t3 : ∀ j, 2 * (D.toil j.1 n * b j) + D.cares j.1 n * M.C h j j + one D s δ Y j.1 n (count M D s δ N n j h - 1) (Y ^ 2 / M.C h j j + (δ j.1 ^ 2 + b j) / 2) ≤ univ.inf' univ_nonempty fun J : Fin (N + 1) => one D s δ Y j.1 (n + 1) J (Y ^ 2 / M.C h j j) := fun j => by
        refine Finset.le_inf' _ _ fun J _ => ((count_ok M N n j).2 h J).trans' (le_of_eq ?_)
        rw [one, div_div_cancel₀ hY2.ne', hbd, width]; ring
      have t4 := sum_le_sum fun j (_ : j ∈ univ) => t3 j
      rw [sum_add_distrib, sum_add_distrib, ← mul_sum] at t4
      rw [apart]; linarith
    rw [h7]
    have e : ∀ a b c d : ℝ≥0∞, a + b + (c + d) = a + c + (b + d) := fun _ _ _ _ => add_add_add_comm _ _ _ _
    rw [e, ← ENNReal.ofReal_add h8 (toss_nonneg fun l => toss_nonneg (hz l))]
    exact add_le_add_left (ENNReal.ofReal_le_ofReal h9) _

/-- At a start with nothing between the directions, any plans will do as a bound. -/
lemma apart_le {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hC : C = diagonal fun j => S j.1) (N) (J : Fin m → ℕ) : apart D s δ Y N N C ≤ ∑ j : Fin m × Bool, one D s δ Y j.1 N (J j.1) (Y ^ 2 / S j.1) := by
  refine sum_le_sum fun j _ => (Finset.inf'_le _ (mem_univ (⟨min (J j.1) N, by omega⟩ : Fin (N + 1)))).trans_eq ?_
  rw [hC, diagonal_apply_eq]
  rcases le_total (J j.1) N with hh | hh
  · simp only [min_eq_left hh]
  · simp only [min_eq_right hh]; exact one_cap _ _ _ le_rfl hh

variable {W' H' : Type*} [Fintype W'] [Nonempty W'] [MeasurableSpace H'] (M' : Memory m W' H' Y) {σ' : ℕ → H' → W' → Vec m}

/-- For a circle some plan loses little more than any agent does (the step inside `every_k`, by itself). -/
lemma circle_plan (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) {K : ℝ} (hK : ∀ i, D.k i ≤ K) (hσ : ∀ n l, Measurable fun h => σ' n h l) (N)
    {h : H} {h' : H'} (hC : M.C h = diagonal fun j => S j.1) (hC' : M'.C h' = M.C h) (hf : Fit M L h) (hx : ∀ j, |M'.place h' j| ≤ L j.1) (i) (hfin : ∫⁻ w, M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h' ≠ ⊤) :
    ∃ J : ℕ, one D s δ Y i N J (Y ^ 2 / S i) ≤ (6 * K + K ^ 3 / 2) * (∫⁻ w, M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h').toReal := by
  have hY2 : 0 < Y ^ 2 := by positivity
  set B := ∫⁻ w, M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h' with hB
  have hi := hS i; have ht := D.t_pos i; have hk := D.k_ge i
  obtain ⟨hL, f1, f2⟩ := start_fits M hS hR hC hf i
  have hP : 0 < Y ^ 2 / S i := by positivity
  have tl : ∀ w, Y ^ 2 * tale M' D i w h' ≤ D.k i * (Y ^ 2 / S i) := fun w => by
    obtain ⟨u1, -, u3⟩ := turn_ok i w
    have e2 : turn i w ⬝ᵥ (M'.C h')⁻¹ *ᵥ turn i w = 1 / S i := by
      rw [hC', hC, inv_eq_right_inv (B := diagonal fun j : Fin m × Bool => 1 / S j.1) (by rw [diagonal_mul_diagonal]; simp [(hS _).ne']), diag_form, Fintype.sum_prod_type, sum_eq_single i (fun l _ hl => by simp [u3 (l, true) hl, u3 (l, false) hl]) (by simp), Fintype.sum_bool]
      linear_combination 1 / S i * u1
    have e3 : (M'.place h' ⬝ᵥ turn i w) ^ 2 ≤ Y ^ 2 / S i := by
      rw [turn_dot]
      have h1 := sq_le_sq' (abs_le.1 (hx (i, true))).1 (abs_le.1 (hx (i, true))).2
      have h2 := sq_le_sq' (abs_le.1 (hx (i, false))).1 (abs_le.1 (hx (i, false))).2
      have h3 := sq_nonneg (M'.place h' (i, true) * turn i w (i, false) - M'.place h' (i, false) * turn i w (i, true))
      have h4 : (M'.place h' (i, true) ^ 2 + M'.place h' (i, false) ^ 2) * (turn i w (i, true) ^ 2 + turn i w (i, false) ^ 2) = M'.place h' (i, true) ^ 2 + M'.place h' (i, false) ^ 2 := by rw [u1, mul_one]
      simp only at h1 h2
      nlinarith
    have h4 := mul_le_mul_of_nonneg_left e3 (by linarith : 0 ≤ D.k i - 1)
    rw [tale, e2, mul_add, mul_div_cancel₀ _ hY2.ne']
    have : Y ^ 2 * (1 / S i) = Y ^ 2 / S i := by ring
    rw [this]; linarith
  have h1 := circle_floor M' (D := D) (δ := δ) hY hσ i N h' (P := D.k i * (Y ^ 2 / S i)) (B := B.toReal) (by positivity) tl ENNReal.toReal_nonneg (by rw [ENNReal.ofReal_toReal hfin])
  have s0 : 0 < s i := lt_of_lt_of_le (by positivity) (hs i)
  obtain ⟨J, hJ⟩ := one_near (s := s) hY i N hP (by positivity) le_rfl s0 (by rw [div_div_cancel₀ hY2.ne']; exact (div_le_iff₀' (by positivity)).1 (hs i)) f1 ENNReal.toReal_nonneg h1
  refine ⟨J, hJ.trans (mul_le_mul_of_nonneg_right ?_ ENNReal.toReal_nonneg)⟩
  have := hK i; have := pow_le_pow_left₀ (by linarith) (hK i) 3
  linarith

/-- **The cheap agent beside any other**: the same factor and the same constant as `against_any`, for whatever directions are kicked. -/
theorem cheap_any (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hR0 : ∀ i, 0 < R i) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) {K : ℝ} (hK1 : 1 ≤ K) (hK : ∀ i, D.k i ≤ K) (hσ : ∀ n l, Measurable fun h => σ' n h l) {N : ℕ} (hN : 0 < N) (hRN : ∀ i, 2 * S i * Real.log N ≤ R i ^ 2)
    {h : H} {h' : H'} (hμ : M.mean h = 0) (hC : M.C h = diagonal fun j => S j.1) (hC' : M'.C h' = M.C h) (hf : Fit M L h) (hx : ∀ j, |M'.place h' j| ≤ L j.1) :
    ∫⁻ w, M.bel h w * M.toll δ (lack M D) (cheap M D s δ R N) N w h ≤ ENNReal.ofReal (12 * K + K ^ 3) * (∫⁻ w, M'.bel h' w * M'.toll δ (lack M' D) σ' N w h') + ENNReal.ofReal (∑ i, 8 * D.k i ^ 2 / D.t i * (S i ^ 2 / R i ^ 2)) := by
  refine (cheap_loses M hY hR N N h hf).trans (add_le_add ?_ (beyond_small M hμ hS hC hR0 hN hRN))
  set B : Fin m → ℝ≥0∞ := fun i => ∫⁻ w, M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h' with hB
  have e1 : ∫⁻ w, M'.bel h' w * M'.toll δ (lack M' D) σ' N w h' = ∑ i, B i := by
    have mm : ∀ i, Measurable fun w => M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h' := fun i => (M'.bel_meas h').mul ((M'.toll_meas (δ := δ) (lacks_plain M' i) hσ N).comp (measurable_id.prodMk measurable_const : Measurable fun w : Vec m => (w, h')))
    rw [hB, ← lintegral_finsetSum _ fun i _ => mm i]
    refine lintegral_congr fun w => ?_
    rw [← mul_sum, ← M'.toll_sum univ (lacks_plain M') hσ]; rfl
  rw [e1]
  by_cases hfin : ∃ i, B i = ⊤
  · obtain ⟨i, hi⟩ := hfin
    have : ∑ i, B i = ⊤ := by rw [ENNReal.sum_eq_top]; exact ⟨i, mem_univ i, hi⟩
    rw [this, ENNReal.mul_top (by rw [ne_eq, ENNReal.ofReal_eq_zero, not_le]; positivity)]; exact le_top
  simp only [not_exists] at hfin
  choose J hJ using fun i => circle_plan M M' hY hS hR hs hK hσ N hC hC' hf hx i (hfin i)
  have h2 : ∑ j : Fin m × Bool, one D s δ Y j.1 N (J j.1) (Y ^ 2 / S j.1) ≤ (12 * K + K ^ 3) * ∑ i, (B i).toReal := by
    rw [Fintype.sum_prod_type, mul_sum]
    refine sum_le_sum fun i _ => ?_
    rw [Fintype.sum_bool]; have := hJ i; simp only; linarith
  have h3 : (∑ i, B i) = ENNReal.ofReal (∑ i, (B i).toReal) := by
    rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => ENNReal.toReal_nonneg]; exact sum_congr rfl fun i _ => (ENNReal.ofReal_toReal (hfin i)).symm
  rw [h3, ← ENNReal.ofReal_mul (by positivity)]
  exact ENNReal.ofReal_le_ofReal ((apart_le hC N J).trans h2)

open Classical in
/-- **and in numbers**, as `by_direction`. -/
theorem cheap_direction (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hR0 : ∀ i, 0 < R i) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) {N : ℕ} (hN : 0 < N) (hRN : ∀ i, 2 * S i * Real.log N ≤ R i ^ 2)
    {h : H} (hμ : M.mean h = 0) (hC : M.C h = diagonal fun j => S j.1) (hf : Fit M L h) (shown : Finset (Fin m)) (hδ : ∀ i ∈ shown, δ i ≠ 0) :
    ∫⁻ w, M.bel h w * M.toll δ (lack M D) (cheap M D s δ R N) N w h ≤ ENNReal.ofReal (∑ i ∈ shown, D.k i ^ 2 / D.t i * (S i + 2 * Y ^ 2 / δ i ^ 2 * Real.log (1 + N * (S i * δ i ^ 2) / (2 * Y ^ 2)))
      + ∑ i ∈ shownᶜ, ((4 + 3 * D.k i ^ 2) * (Y * √N) + (4 + D.k i ^ 2) * (D.t i * s i))) + ENNReal.ofReal (∑ i, 8 * D.k i ^ 2 / D.t i * (S i ^ 2 / R i ^ 2)) := by
  refine (cheap_loses M hY hR N N h hf).trans (add_le_add (ENNReal.ofReal_le_ofReal ?_) (beyond_small M hμ hS hC hR0 hN hRN))
  have hY2 : 0 < Y ^ 2 := by positivity
  have hP : ∀ i, 0 < Y ^ 2 / S i := fun i => by have := hS i; positivity
  have hs0 : ∀ i, 0 < s i := fun i => lt_of_lt_of_le (by have := hS i; have := D.t_pos i; positivity) (hs i)
  have still := fun i => one_still (D := D) (s := s) (δ := δ) hY i (hs0 i) (hP i) (by rw [div_div_cancel₀ hY2.ne']; exact (div_le_iff₀' (by have := D.t_pos i; positivity)).1 (hs i)) N
  choose J hJ using still
  let J' : Fin m → ℕ := fun i => if i ∈ shown then 0 else J i
  refine (apart_le hC N J').trans ?_
  rw [Fintype.sum_prod_type, ← sum_add_sum_compl shown]
  refine add_le_add (sum_le_sum fun i hi => ?_) (sum_le_sum fun i hi => ?_)
  · have h2 := one_shown (D := D) (s := s) hY i (hs0 i).le (hδ i hi) N (hP i)
    have h3 := hS i
    simp only [Fintype.sum_bool, J', hi, ite_true]
    refine (add_le_add h2 h2).trans_eq ?_
    rw [div_div_cancel₀ hY2.ne', show (N : ℝ) * δ i ^ 2 / (2 * (Y ^ 2 / S i)) = N * (S i * δ i ^ 2) / (2 * Y ^ 2) by field_simp]
    ring
  · have hi' := mem_compl.1 hi
    simp only [Fintype.sum_bool, J', hi', ite_false]
    linarith [hJ i]
end Cheap

/-! ### `lack` is what is lost in pay -/

section Pay
variable {W H : Type*} [Fintype W] [Nonempty W] [MeasurableSpace H] (M : Memory m W H Y)

/-- What an act costs besides what its landing pays along `v`: what is left of `Law.pays`. -/
noncomputable def strain (D : Law m) (x a z : Vec m) : ℝ := -∑ j, (D.q j.1 / 2 * z j ^ 2 + D.ρ j.1 / 2 * (a j - D.a j.1 * x j) ^ 2)

lemma pays_eq (w x a z : Vec m) : D.pays w x a z = z ⬝ᵥ w + strain D x a z := by
  rw [Law.pays, strain, dotProduct, ← sub_eq_add_neg, ← sum_sub_distrib]; exact sum_congr rfl fun j _ => by ring

/-- **What an agent is paid in the mean over `n` acts in the world `w`**: at each act `y`, which is what it sees, and the strain. -/
noncomputable def earn (D : Law m) (δ : Fin m → ℝ) (σ : ℕ → H → W → Vec m) : ℕ → Vec m → H → ℝ
  | 0, _, _ => 0
  | n + 1, w, h => ∑ l, (Fintype.card W : ℝ)⁻¹ * toss fun ε => ∫ y, Belief.normal (lands δ (σ n h l) ε ⬝ᵥ w) (Y ^ 2) y *
      (y + strain D (M.place h) (σ n h l) (lands δ (σ n h l) ε) + earn D δ σ n w (M.nx h l (lands δ (σ n h l) ε) y))

lemma mid_real {O : Type*} [Fintype O] [Nonempty O] {F : O → ℝ≥0∞} (h : ∀ o, F o ≠ ⊤) : (mid F).toReal = ∑ o, (Fintype.card O : ℝ)⁻¹ * (F o).toReal := by
  rw [mid, ENNReal.toReal_sum fun o _ => ENNReal.mul_ne_top (by simp) (h o)]
  exact sum_congr rfl fun o _ => by rw [ENNReal.toReal_mul, ENNReal.toReal_inv, ENNReal.toReal_natCast]

lemma toss_real {k : Type*} [Fintype k] [DecidableEq k] {F : (k → Bool) → ℝ≥0∞} (h : ∀ ε, F ε ≠ ⊤) : (mid F).toReal = toss fun ε => (F ε).toReal := by
  have e : F = fun ε => ENNReal.ofReal (F ε).toReal := funext fun ε => (ENNReal.ofReal_toReal (h ε)).symm
  conv_lhs => rw [e]
  rw [mid_toss fun _ => ENNReal.toReal_nonneg, ENNReal.toReal_ofReal (toss_nonneg fun _ => ENNReal.toReal_nonneg)]

lemma toss_sub {k : Type*} [Fintype k] [DecidableEq k] (F G : (k → Bool) → ℝ) : toss (fun ε => F ε - G ε) = toss F - toss G := by
  have h := toss_add (fun ε => F ε - G ε) G
  simp only [sub_add_cancel] at h; linarith

lemma mid_le {O : Type*} [Fintype O] [Nonempty O] {F : O → ℝ≥0∞} {c : ℝ≥0∞} (h : ∀ o, F o ≤ c) : mid F ≤ c := (mid_mono h).trans_eq (mid_const c)

variable {σ : ℕ → H → W → Vec m} {A B : ℝ}

lemma lack_top (n w h a) : lack M D n w h a ≠ ⊤ := by
  rw [lack_flat]; exact ENNReal.sum_ne_top.2 fun _ _ => ENNReal.ofReal_ne_top

lemma lack_real (n w h) (a : Vec m) : (lack M D n w h a).toReal = ∑ j, D.toil j.1 n * (a j - D.best n (M.place h) w j) ^ 2 := by
  have h0 : ∀ j : Fin m × Bool, 0 ≤ D.toil j.1 n * (a j - D.best n (M.place h) w j) ^ 2 := fun j => mul_nonneg (D.toil_nonneg _ _) (sq_nonneg _)
  rw [lack_flat, ← ENNReal.ofReal_sum_of_nonneg fun j _ => h0 j, ENNReal.toReal_ofReal (sum_nonneg fun j _ => h0 j)]

/-- In bounds, what is lacked is bounded, -/
lemma lack_bound (n) (w : Vec m) : ∃ c : ℝ, 0 ≤ c ∧ ∀ h a, (∀ j, |M.place h j| ≤ B) → (∀ j, |a j| ≤ A) → lack M D n w h a ≤ ENNReal.ofReal c := by
  set c : Fin m × Bool → ℝ := fun j => D.toil j.1 n * (A + (|D.lead j.1 n * w j| + |D.ρ j.1 * D.a j.1| * B) / (D.q j.1 + D.stay j.1 n + D.ρ j.1)) ^ 2 with hc
  have c0 : ∀ j, 0 ≤ c j := fun j => mul_nonneg (D.toil_nonneg _ _) (sq_nonneg _)
  refine ⟨∑ j, c j, sum_nonneg fun j _ => c0 j, fun h a hx ha => ?_⟩
  rw [lack_flat, ENNReal.ofReal_sum_of_nonneg fun j _ => c0 j]
  refine sum_le_sum fun j _ => ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (sq_le_sq.2 ?_) (D.toil_nonneg _ _))
  have hT := D.den_pos j.1 n
  refine (abs_sub _ _).trans ((add_le_add (ha j) ?_).trans (le_abs_self _))
  rw [Law.best, abs_div, abs_of_pos hT]
  refine div_le_div_of_nonneg_right ((abs_add_le _ _).trans (add_le_add_right ?_ _)) hT.le
  rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hx j) (abs_nonneg _)

/-- and so is the toll. -/
lemma toll_bound (hY : 0 < Y) (hA : ∀ n h l j, |σ n h l j| ≤ A) (hB : ∀ n h l ε j, |lands δ (σ n h l) ε j| ≤ B) (w : Vec m) : ∀ n, ∃ c : ℝ, 0 ≤ c ∧ ∀ h, (∀ j, |M.place h j| ≤ B) → M.toll δ (lack M D) σ n w h ≤ ENNReal.ofReal c
  | 0 => ⟨0, le_rfl, fun h _ => by simp [Memory.toll]⟩
  | n + 1 => by
    obtain ⟨c, hc, h1⟩ := toll_bound hY hA hB w n
    obtain ⟨c', hc', h2⟩ := lack_bound M (D := D) (A := A) (B := B) n w
    refine ⟨c' + c, by positivity, fun h hx => ?_⟩
    rw [Memory.toll, ENNReal.ofReal_add hc' hc]
    refine mid_le fun l => add_le_add (h2 h _ hx (hA n h l)) (mid_le fun ε => ?_)
    calc _ ≤ ∫⁻ y, nrm Y (lands δ (σ n h l) ε ⬝ᵥ w) y * ENNReal.ofReal c := lintegral_mono fun y => mul_le_mul_right (h1 _ fun j => by rw [M.place_nx]; exact hB n h l ε j) _
      _ = _ := by rw [lintegral_mul_const _ (Memory.nrm_meas _), nrm_one hY, one_mul]

/-- **What an agent earns is what who is told `w` earns, less its `toll` by `lack`**, in every world, for normal chance in the pay and for any agent whose acts are bounded. So `lack` is the whole loss in pay and no constant is left out. -/
theorem paid (hY : 0 < Y) (hσ : ∀ n l, Measurable fun h => σ n h l) (hA : ∀ n h l j, |σ n h l j| ≤ A) (hB : ∀ n h l ε j, |lands δ (σ n h l) ε j| ≤ B) (w : Vec m) : ∀ n h, (∀ j, |M.place h j| ≤ B) →
    earn M D δ σ n w h = D.tells δ w n (M.place h) - (M.toll δ (lack M D) σ n w h).toReal
  | 0, h, _ => by simp [earn, Memory.toll, Law.tells, Law.won, Law.lead, Law.stay, Law.shake]
  | n + 1, h, hx => by
    have hY2 : 0 < Y ^ 2 := by positivity
    obtain ⟨c, hc, h1⟩ := toll_bound M (D := D) hY hA hB w n
    have hz : ∀ l ε y j, |M.place (M.nx h l (lands δ (σ n h l) ε) y) j| ≤ B := fun l ε y j => by rw [M.place_nx]; exact hB n h l ε j
    set I : W → (Fin m × Bool → Bool) → ℝ≥0∞ := fun l ε => ∫⁻ y, nrm Y (lands δ (σ n h l) ε ⬝ᵥ w) y * M.toll δ (lack M D) σ n w (M.nx h l (lands δ (σ n h l) ε) y) with hI
    have mT : ∀ l ε, Measurable fun y => M.toll δ (lack M D) σ n w (M.nx h l (lands δ (σ n h l) ε) y) := fun l ε =>
      (M.toll_meas (δ := δ) (lack_plain M) hσ n).comp (measurable_const.prodMk (M.nx_meas l _ h) : Measurable fun y => (w, M.nx h l (lands δ (σ n h l) ε) y))
    have Ifin : ∀ l ε, I l ε ≠ ⊤ := fun l ε => by
      refine ne_top_of_le_ne_top (ENNReal.ofReal_ne_top (r := c)) ?_
      calc _ ≤ ∫⁻ y, nrm Y (lands δ (σ n h l) ε ⬝ᵥ w) y * ENNReal.ofReal c := lintegral_mono fun y => mul_le_mul_right (h1 _ (hz l ε y)) _
        _ = _ := by rw [lintegral_mul_const _ (Memory.nrm_meas _), nrm_one hY, one_mul]
    have inner : ∀ l ε, ∫ y, Belief.normal (lands δ (σ n h l) ε ⬝ᵥ w) (Y ^ 2) y * (y + strain D (M.place h) (σ n h l) (lands δ (σ n h l) ε) + earn M D δ σ n w (M.nx h l (lands δ (σ n h l) ε) y))
        = D.pays w (M.place h) (σ n h l) (lands δ (σ n h l) ε) + D.tells δ w n (lands δ (σ n h l) ε) - (I l ε).toReal := fun l ε => by
      set z := lands δ (σ n h l) ε with hzd
      obtain ⟨n1, n2⟩ := Belief.normal_integral (z ⬝ᵥ w) hY2
      obtain ⟨m1, m2⟩ := normal_mean (z ⬝ᵥ w) hY2
      have e1 : ∀ y, Belief.normal (z ⬝ᵥ w) (Y ^ 2) y * (M.toll δ (lack M D) σ n w (M.nx h l z y)).toReal = (nrm Y (z ⬝ᵥ w) y * M.toll δ (lack M D) σ n w (M.nx h l z y)).toReal := fun y => by
        rw [ENNReal.toReal_mul, nrm, ENNReal.toReal_ofReal (normal_nonneg _ _ _)]
      have mm : AEMeasurable (fun y => nrm Y (z ⬝ᵥ w) y * M.toll δ (lack M D) σ n w (M.nx h l z y)) volume := ((Memory.nrm_meas _).mul (mT l ε)).aemeasurable
      have i1 : Integrable fun y => (nrm Y (z ⬝ᵥ w) y * M.toll δ (lack M D) σ n w (M.nx h l z y)).toReal := integrable_toReal_of_lintegral_ne_top mm (Ifin l ε)
      have i2 : ∫ y, (nrm Y (z ⬝ᵥ w) y * M.toll δ (lack M D) σ n w (M.nx h l z y)).toReal = (I l ε).toReal := integral_toReal mm (ae_lt_top' mm (Ifin l ε))
      have e2 : ∀ y, Belief.normal (z ⬝ᵥ w) (Y ^ 2) y * (y + strain D (M.place h) (σ n h l) z + earn M D δ σ n w (M.nx h l z y))
          = (y * Belief.normal (z ⬝ᵥ w) (Y ^ 2) y + (strain D (M.place h) (σ n h l) z + D.tells δ w n z) * Belief.normal (z ⬝ᵥ w) (Y ^ 2) y) - (nrm Y (z ⬝ᵥ w) y * M.toll δ (lack M D) σ n w (M.nx h l z y)).toReal := fun y => by
        rw [paid hY hσ hA hB w n _ (hz l ε y), M.place_nx, ← e1]; ring
      have n3 := n1.const_mul (strain D (M.place h) (σ n h l) z + D.tells δ w n z)
      have i3 : Integrable fun y => y * Belief.normal (z ⬝ᵥ w) (Y ^ 2) y + (strain D (M.place h) (σ n h l) z + D.tells δ w n z) * Belief.normal (z ⬝ᵥ w) (Y ^ 2) y := m1.add n3
      simp only [e2]
      rw [integral_sub i3 i1, integral_add m1 n3, integral_const_mul, m2, n2, i2, pays_eq]; ring
    have each : ∀ l, (toss fun ε => ∫ y, Belief.normal (lands δ (σ n h l) ε ⬝ᵥ w) (Y ^ 2) y * (y + strain D (M.place h) (σ n h l) (lands δ (σ n h l) ε) + earn M D δ σ n w (M.nx h l (lands δ (σ n h l) ε) y)))
        = D.tells δ w (n + 1) (M.place h) - (lack M D n w h (σ n h l) + mid (I l)).toReal := fun l => by
      have hI' : mid (I l) ≠ ⊤ := ENNReal.sum_ne_top.2 fun ε _ => ENNReal.mul_ne_top (by simp) (Ifin l ε)
      simp only [inner]
      rw [toss_sub, D.lack, ENNReal.toReal_add (lack_top M _ _ _ _) hI', lack_real, toss_real (Ifin l)]; ring
    have hfin : ∀ l, lack M D n w h (σ n h l) + mid (I l) ≠ ⊤ := fun l => ENNReal.add_ne_top.2 ⟨lack_top M _ _ _ _, ENNReal.sum_ne_top.2 fun ε _ => ENNReal.mul_ne_top (by simp) (Ifin l ε)⟩
    have e3 : M.toll δ (lack M D) σ (n + 1) w h = mid fun l => lack M D n w h (σ n h l) + mid (I l) := rfl
    have hW : (Fintype.card W : ℝ) ≠ 0 := by simp
    rw [e3, mid_real hfin, earn]
    simp only [each, mul_sub]
    rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_inv_cancel_left₀ hW]
end Pay

/-! ### The mean that is acted on -/

/-- **The mean held in bounds has more wrong than the filter says**, by just how far it was moved. `honest` is about the filter's own mean. -/
theorem held {W H : Type*} [Fintype W] [Nonempty W] [MeasurableSpace H] (M : Memory m W H Y) (hY : 0 < Y) (h : H) (j : Fin m × Bool) (r : ℝ) :
    ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - clip r (M.mean h j)) ^ 2) = ENNReal.ofReal (M.C h j j + (M.mean h j - clip r (M.mean h j)) ^ 2) := by
  have h1 := M.square hY h (Pi.single j 1) (clip r (M.mean h j))
  rw [← entry (M.C h) j] at h1
  simp only [single_dotProduct, one_mul] at h1
  rw [h1, add_comm]

/-! ### A body for which the claim says something -/

section Body
variable {W H : Type*} [Fintype W] [Nonempty W] [MeasurableSpace H]

/-- The still body: nothing is carried over, `q = 1`. -/
def plain (m : ℕ) : Law m := ⟨fun _ => 0, fun _ => 1, fun _ => 0, fun _ => by simp, fun _ => one_pos, fun _ => le_rfl⟩

lemma plain_stay (i : Fin m) : ∀ n, (plain m).stay i n = 0
  | 0 => rfl
  | n + 1 => by simp [Law.stay, plain]
lemma plain_lead (i : Fin m) : ∀ n, (plain m).lead i n = 1
  | 0 => rfl
  | n + 1 => by simp [Law.lead, plain]
lemma plain_t (i : Fin m) : (plain m).t i = 1 := by simp [Law.t, plain]
lemma plain_k (i : Fin m) : (plain m).k i = 1 := by simp [Law.k, Law.t, plain]
lemma plain_toil (i : Fin m) (n) : (plain m).toil i n = 1 / 2 := by rw [Law.toil, plain_stay]; simp [plain]
lemma plain_cares (i : Fin m) (n) : (plain m).cares i n = 1 / 2 := by rw [Law.cares, plain_stay, plain_lead]; simp [plain]
lemma plain_best (n) (x w : Vec m) (j) : (plain m).best n x w j = w j := by rw [Law.best, plain_stay, plain_lead]; simp [plain]

/-- **Doing nothing**, from a mean of 0 and a spread of 1, loses just `N` a circle. -/
theorem rest (M : Memory m W H Y) (hY : 0 < Y) {h : H} (hμ : M.mean h = 0) (hC : M.C h = diagonal fun _ => 1) (N : ℕ) :
    ∫⁻ w, M.bel h w * M.toll (fun _ => 0) (lack M (plain m)) (fun _ _ _ => 0) N w h = ENNReal.ofReal (m * N) := by
  have h1 : ∀ w n h, M.toll (fun _ => 0) (lack M (plain m)) (fun _ _ _ => 0) n w h = n * ∑ j : Fin m × Bool, ENNReal.ofReal (1 / 2 * (w j) ^ 2) := fun w n => by
    induction n with
    | zero => intro h; simp [Memory.toll]
    | succ n ih =>
      intro h
      have e : lack M (plain m) n w h 0 = ∑ j : Fin m × Bool, ENNReal.ofReal (1 / 2 * (w j) ^ 2) := by
        rw [lack_flat]; exact sum_congr rfl fun j _ => by rw [plain_toil, plain_best]; simp
      rw [Memory.toll]
      simp only [Memory.go, ih, e]
      have e2 : ∀ (c : ℝ≥0∞) (x : ℝ), ∫⁻ y, nrm Y x y * c = c := fun c x => by rw [lintegral_mul_const _ (Memory.nrm_meas _), nrm_one hY, one_mul]
      simp only [e2, mid_const]
      push_cast; ring
  have h2 : ∀ j : Fin m × Bool, ∫⁻ w, M.bel h w * ENNReal.ofReal (1 / 2 * (w j) ^ 2) = ENNReal.ofReal (1 / 2) := fun j => by
    have := one_lacks (D := plain m) M hY 0 h 0 j
    simp only [plain_toil, plain_cares, plain_best, hμ, hC, diagonal_apply_eq, Pi.zero_apply] at this
    simpa using this
  have mm : ∀ j : Fin m × Bool, Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal (1 / 2 * (w j) ^ 2) := fun j => (M.bel_meas h).mul (((measurable_pi_apply j).pow_const 2).const_mul _).ennreal_ofReal
  have e : ∀ w, M.bel h w * ((N : ℝ≥0∞) * ∑ j : Fin m × Bool, ENNReal.ofReal (1 / 2 * (w j) ^ 2)) = N * ∑ j : Fin m × Bool, M.bel h w * ENNReal.ofReal (1 / 2 * (w j) ^ 2) := fun w => by rw [mul_left_comm, mul_sum]
  simp only [h1, e]
  rw [lintegral_const_mul _ (Finset.measurable_sum _ fun j _ => mm j), lintegral_finsetSum _ fun j _ => mm j]
  simp only [h2]
  rw [← ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
  congr 1
  simp only [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_bool, nsmul_eq_mul]; push_cast; ring

/-- `2 log 1e6 ≤ 5.3²`. -/
lemma log_mio : Real.log ((10 ^ 6 : ℕ) : ℝ) ≤ 14 := by
  push_cast
  rw [Real.log_le_iff_le_exp (by positivity)]
  have h1 := Real.quadratic_le_exp_of_nonneg (by norm_num : (0:ℝ) ≤ 1 / 16)
  have h2 := pow_le_pow_left₀ (by norm_num) h1 224
  have h3 : Real.exp (1 / 16) ^ 224 = Real.exp 14 := by rw [← Real.exp_natCast_mul]; norm_num
  rw [← h3]; refine le_trans ?_ h2; norm_num

/-- **All that is asked is met at a million acts, and the bound says something there**: `m` circles, none kicked, spread and stray 1, `R = 5.3`, `L = 6.3`, `Y = 9 √m`. The cheap agent loses at most `63006 m √m`; who does nothing loses `1000000 m` (`rest`). So it is below doing nothing up to 250 circles. -/
theorem body (hm : 0 < m) (hY : Y = 9 * √m) (M : Memory m (Fin m × Bool → Bool) H Y) {h : H} (hx : M.place h = 0) (hμ : M.mean h = 0) (hC : M.C h = diagonal fun _ => 1) :
    ∫⁻ w, M.bel h w * M.toll (fun _ => 0) (lack M (plain m)) (cheap M (plain m) (fun _ => 1) (fun _ => 0) (fun _ => 5.3) (10 ^ 6)) (10 ^ 6) w h ≤ ENNReal.ofReal (63006 * (m * √m)) := by
  have hm1 : (1:ℝ) ≤ m := by exact_mod_cast hm
  have hr : 1 ≤ √(m:ℝ) := Real.one_le_sqrt.2 hm1
  have hY0 : 0 < Y := by rw [hY]; positivity
  have hY2 : Y ^ 2 = 81 * m := by rw [hY, mul_pow, Real.sq_sqrt (by positivity)]; norm_num
  have hR : Room (plain m) (fun _ => 1) (fun _ => 0) (fun _ => 5.3) (fun _ => 6.3) := fun i => by
    rw [plain_k, plain_t]; norm_num
  have hf : Fit M (fun _ => 6.3) h := start_ok M (S := fun _ => 1) (fun _ => zero_le_one) hC (fun j => by rw [hx]; norm_num) (by
    rw [hY2, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; nlinarith)
  have h1 := cheap_direction M (D := plain m) (s := fun _ => 1) (δ := fun _ => 0) (S := fun _ => 1) hY0 (fun _ => one_pos) hR (fun _ => by norm_num) (fun i => by rw [plain_t]; norm_num) (N := 10 ^ 6) (by norm_num) (fun i => by have := log_mio; norm_num at this ⊢; linarith) hμ hC hf ∅ (by simp)
  refine h1.trans ?_
  have hN : √((10 ^ 6 : ℕ) : ℝ) = 1000 := by rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by norm_num)]; norm_num
  simp only [plain_k, plain_t, hN, compl_empty, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, card_empty, Nat.cast_zero, zero_mul, zero_add]
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [hY]
  have : (m : ℝ) ≤ m * √m := by nlinarith
  norm_num; nlinarith

/-- There is such a record. -/
noncomputable def lots (hY : 0 < Y) : Memory m W (Vec m × {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ // C.PosDef} × Vec m) Y :=
  { own m hY with
    nx := fun h _ z y => (own m hY).nx h () z y
    mnx := fun _ => (own m hY).mnx ()
    place_nx := fun h _ z y => (own m hY).place_nx h () z y
    C_nx := fun h _ z y => (own m hY).C_nx h () z y
    mean_nx := fun h _ z y => (own m hY).mean_nx h () z y }
end Body

/-! ### The simple price -/

section Simple
variable {q c r s f P : ℝ}

/-- **The simple price is worse by a factor without bound**: for every `A` there are `N` and `J ≤ N` so that it strays at each of the first `J` acts and pays for these alone `A` times what certainty, shown `f` an act, loses in all. -/
theorem eager_worse (hq : 0 < q) (hs : 0 < s) (hf : 0 < f) (hP : 0 < P) (hcr : 0 < c * r) (A : ℝ) : ∃ N J : ℕ, J ≤ N ∧ (∀ j < J, Asks q c r s (N - j) (eager q c r s f N P j)) ∧ A * ∑ j ∈ range N, c * r / (P + j * f) < J * (q * s) := by
  obtain ⟨κ, hκ⟩ : ∃ κ, κ = c * r := ⟨_, rfl⟩
  rw [← hκ] at hcr
  have sum_log : ∀ n : ℕ, ∑ j ∈ range (n + 1), κ / (P + j * f) ≤ κ / P + κ / f * Real.log ((P + n * f) / P) := fun n => by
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
  set b := q * (P + (s + f)) ^ 2 / κ with hb
  have hb0 : 0 < b := by positivity
  set c₁ := 1 + (3 + b) * f / P with hc₁
  have hc₁0 : 0 < c₁ := by positivity
  set α := κ / P + κ / f * |Real.log c₁| with hα
  have hα0 : 0 < α := by positivity
  set β := 4 * (κ / f) with hβ
  have hβ0 : 0 < β := by positivity
  obtain ⟨M, hM⟩ := exists_nat_gt (|A| * (α + β) / (q * s))
  have hM0 : (0:ℝ) < M := lt_of_le_of_lt (by positivity) hM
  have hM1 : (1:ℝ) ≤ M := by exact_mod_cast hM0
  rw [div_lt_iff₀ (by positivity)] at hM
  set J := M ^ 2 with hJ
  have hJ1 : (1:ℝ) ≤ (J : ℝ) := by rw [hJ]; push_cast; exact one_le_pow₀ hM1
  set e := q * (P + J * (s + f)) ^ 2 / κ with he
  have he0 : 0 ≤ e := by positivity
  have c1 := Nat.le_ceil e
  have c2 := Nat.ceil_lt_add_one he0
  refine ⟨J + ⌈e⌉₊ + 1, J, by omega, fun j hj => eager_errs hq.le hs hf.le hP (by rw [← hκ]; exact hcr.le) ?_ j hj, ?_⟩
  · rw [← hκ]; push_cast
    have : e < J + ⌈e⌉₊ + 1 - J := by linarith
    calc _ = e * κ := by rw [he]; field_simp
      _ < _ := mul_lt_mul_of_pos_right this hcr
  rw [← hκ]
  have he1 : e ≤ b * J ^ 2 := by
    rw [he, hb, div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ hcr.le
    rw [mul_assoc, ← mul_pow]
    refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ 2) hq.le
    nlinarith
  have hJ2 : (J:ℝ) ≤ J ^ 2 := by nlinarith
  have h1 : (P + ((J + ⌈e⌉₊ : ℕ) : ℝ) * f) / P ≤ c₁ * J ^ 2 := by
    rw [div_le_iff₀ hP]
    have h2 : ((J + ⌈e⌉₊ : ℕ) : ℝ) ≤ (3 + b) * J ^ 2 := by push_cast; nlinarith
    have h3 := mul_le_mul_of_nonneg_right h2 hf.le
    have e1 : c₁ * J ^ 2 * P = P * J ^ 2 + (3 + b) * J ^ 2 * f := by rw [hc₁]; field_simp
    rw [e1]; nlinarith
  have h2 : Real.log ((P + ((J + ⌈e⌉₊ : ℕ) : ℝ) * f) / P) ≤ |Real.log c₁| + 4 * M := by
    refine (Real.log_le_log (by positivity) h1).trans ?_
    rw [Real.log_mul hc₁0.ne' (by positivity), Real.log_pow, hJ]
    push_cast
    rw [Real.log_pow]
    have := Real.log_le_sub_one_of_pos hM0
    have := le_abs_self (Real.log c₁)
    push_cast; linarith
  have h3 := (sum_log (J + ⌈e⌉₊)).trans (add_le_add_right (mul_le_mul_of_nonneg_left h2 (by positivity)) _)
  have h0 : 0 ≤ ∑ j ∈ range (J + ⌈e⌉₊ + 1), κ / (P + j * f) := sum_nonneg fun j _ => by positivity
  calc _ ≤ |A| * ∑ j ∈ range (J + ⌈e⌉₊ + 1), κ / (P + j * f) := mul_le_mul_of_nonneg_right (le_abs_self A) h0
    _ ≤ |A| * (α + β * M) := mul_le_mul_of_nonneg_left (h3.trans_eq (by rw [hα, hβ]; ring)) (abs_nonneg A)
    _ ≤ |A| * (α + β) * M := by nlinarith [mul_nonneg (abs_nonneg A) hα0.le]
    _ < M * (q * s) * M := mul_lt_mul_of_pos_right hM hM0
    _ = _ := by rw [hJ]; push_cast; ring
end Simple
end Checks
end FullBelief
end Bamdp

#print axioms Bamdp.FullBelief.Checks.alone_told
#print axioms Bamdp.FullBelief.Checks.cheap_loses
#print axioms Bamdp.FullBelief.Checks.cheap_any
#print axioms Bamdp.FullBelief.Checks.cheap_direction
#print axioms Bamdp.FullBelief.Checks.paid
#print axioms Bamdp.FullBelief.Checks.held
#print axioms Bamdp.FullBelief.Checks.rest
#print axioms Bamdp.FullBelief.Checks.body
#print axioms Bamdp.FullBelief.Checks.lots
#print axioms Bamdp.FullBelief.Checks.eager_worse
