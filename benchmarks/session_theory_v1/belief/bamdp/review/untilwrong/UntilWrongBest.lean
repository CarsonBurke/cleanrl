import BamdpNearBest

/-!
# Reading `BamdpNearBest`

* `no_pay`: at `Y = 2` the class has `f = 0`: places pay nothing. So the table for `ratio` is a bandit alone.
* `ratio_all`: `ratio` for every `N`, with no least length. For short lives the floor is `N / 4` (`floor_short`), and the asker loses 2 an act at most.
* **The aim moves the body.** Pay is `φ(place, act) · v`, `|φ| ≤ 1`, `φ` and the moves known, `v` as in `NearBest`. A move is a draw from one known law and any known map of place, act and draw; places and acts may be infinitely many. To ask one must go there. `floor_moved`: the same floor, for any body and any keys. `visits_most`: where each aim can be gone to and held in `τ` acts (`Goes`), one agent with one sum for each number loses `4 d Y √N + 2 d + 2 τ (d + 1)`. `ratio_moved`: 71 times any agent's loss, if `τ ≤ Y √N`. Losses are against 1 an act; who is told `v` gets that but for `2 τ` (`knows`).
* `later`: a body for it: an act names the aim that pays from the next act on.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NearBest
namespace Checks
open Ladder LossyMemory Account HeldPlan

/-- `Y = 2` leaves nothing for places to pay. -/
theorem no_pay {G B : Type*} {f : G → B → ℝ} (hf : ∀ g b, |f g b| ≤ (2 : ℝ) / 2 - 1) (g b) : f g b = 0 := by
  have := hf g b; norm_num at this; exact this

section Round
open MeasureTheory Complex
variable {G B X H α : Type*} [Fintype X] [Fintype B] [Nonempty B] {m : ℕ}
variable {Q : Map G B X} {f : G → B → ℝ} {Y : ℝ} {aim : α → Fin m × Bool → ℝ} (hm : 0 < m) (hY : 0 < Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (ha : ∀ a, aim a ⬝ᵥ aim a ≤ 1) {b : H → G} {nx : H → B × α → X × Bool → H}

/-- `circle_floor` for a turn of any size. -/
lemma circle_any {N : ℕ} {D : ℝ} (hD0 : 0 < D) (hDm : D * m ≤ 4) (σ : ℕ → H → B × α) (h₀ : H) (i : Fin m) :
    N * D / 4 ≤ (1 + N * D * (D / (12 * Y ^ 2))) * ∫ t, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  obtain ⟨u, hu⟩ := point (mul_nonneg hD0.le hm'.le) hDm
  have hu' : (‖(u : ℂ) - 1‖ / √m) ^ 2 = D := by rw [div_pow, hu, Real.sq_sqrt hm'.le]; field_simp
  set A := fun t => toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ with hA
  have key : ∀ t, N * D / 2 ≤ (1 + N * D * (D / (12 * Y ^ 2))) * (A t + A (turnBy i u * t)) := fun t => by
    set t' := turnBy i u * t
    have near : ∀ a : B × α, (√(off (aim a.2) t' i) - √(off (aim a.2) t i)) ^ 2 ≤ D := fun a => by
      rw [← hu']; exact sq_le_sq' (by linarith [(abs_le.1 (turn_near (aim a.2) t i u)).1]) (abs_le.1 (turn_near (aim a.2) t i u)).2
    have both : ∀ (a : B × α) p q, 0 ≤ p → 0 ≤ q → har p q * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2 ≤ p * off (aim a.2) t i + q * off (aim a.2) t' i := fun a p q hp hq => by
      have := har_sq hp hq (x := √(off (aim a.2) t i)) (y := √(off (aim a.2) t' i))
      rwa [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at this
    have h1 := pair (L := lives (at' hm hY hf ha Q t) b nx) (L' := lives (at' hm hY hf ha Q t') b nx) (σ := σ) rfl (e := fun _ a => off (aim a.2) t i) (e' := fun _ a => off (aim a.2) t' i) (D := D) (κ := D / (12 * Y ^ 2)) hD0.le (by positivity)
      (fun _ a => off_nonneg _ _ _) (fun _ a => off_nonneg _ _ _)
      (fun _ a p q hp hq => (mul_le_mul_of_nonneg_left (by rw [← hu']; exact pow_le_pow_left₀ (by positivity) (turn_far _ _ _ _) 2) (har_nonneg hp hq)).trans (both a p q hp hq))
      (fun h a p q hp hq => by
        set s := (f (b h) a.1 + aim a.2 ⬝ᵥ dir t) / Y with hs
        set s' := (f (b h) a.1 + aim a.2 ⬝ᵥ dir t') / Y with hs'
        have e1 : ∑ o, har (p * (lives (at' hm hY hf ha Q t) b nx).p h a o) (q * (lives (at' hm hY hf ha Q t') b nx).p h a o) = har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)) := by
          rw [Fintype.sum_prod_type]
          refine Eq.trans (b := ∑ x, Q.c (b h) a.1 x * (har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)))) (sum_congr rfl fun x _ => ?_) (by rw [← sum_mul, Q.one, one_mul])
          rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
          simp only [lives, at', world, ite_true, Bool.false_eq_true, ite_false]
          congr 2 <;> ring
        have h2 := har_step hp hq (half hY hf (dir_sq hm t).le ha (b h) a) (half hY hf (dir_sq hm t').le ha (b h) a)
        rw [e1]
        refine le_trans ?_ h2
        have h3 : (s - s') ^ 2 ≤ D * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2 / (4 * Y ^ 2) := by
          have h4 := turn_dot hm (aim a.2) t i u
          have h5 : s - s' = (√(off (aim a.2) t' i) - √(off (aim a.2) t i)) * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) / (2 * Y) := by
            rw [hs, hs', ← sub_div, add_sub_add_left_eq_sub, h4]
            have e2 := Real.sq_sqrt (off_nonneg (aim a.2) t i)
            have e3 := Real.sq_sqrt (off_nonneg (aim a.2) t' i)
            field_simp; linarith
          rw [h5, div_pow, mul_pow, mul_pow]
          have := mul_le_mul_of_nonneg_right (near a) (sq_nonneg (√(off (aim a.2) t i) + √(off (aim a.2) t' i)))
          rw [show (2 : ℝ) ^ 2 = 4 by norm_num]; gcongr
        have h6 := mul_le_mul_of_nonneg_left h3 (har_nonneg hp hq)
        have h7 := mul_le_mul_of_nonneg_left (both a p q hp hq) (by positivity : 0 ≤ D / (12 * Y ^ 2))
        have e3 : har p q * (D * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2 / (4 * Y ^ 2)) = 3 * (D / (12 * Y ^ 2) * (har p q * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2)) := by field_simp; ring
        rw [e3] at h6; linarith) (N := N) N le_rfl h₀ 1 1 zero_le_one zero_le_one
    simp only [har] at h1
    change _ ≤ (1 + N * D * (D / (12 * Y ^ 2))) * (1 * A t + 1 * A t') at h1
    linarith
  have c : Continuous A := toll_cont hm hY hf ha σ (fun n h => by unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)) N h₀
  have c' : Continuous fun t => A (turnBy i u * t) := c.comp (continuous_const.mul continuous_id)
  have h1 := integral_mono (μ := even m) (integrable_const (N * D / 2)) (((fine c).add (fine c')).const_mul (1 + N * D * (D / (12 * Y ^ 2)))) key
  simp only [Pi.add_apply] at h1
  rw [integral_const_mul, integral_add (fine c) (fine c'), integral_mul_left_eq_self A (turnBy i u)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  linarith

lemma toll_nn {H A O : Type*} [Fintype O] {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) : ∀ n h, 0 ≤ toll L σ e n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (he n h) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (toll_nn he n _))

/-- **Short lives**: a quarter of all. -/
theorem floor_short {N : ℕ} (hN : 4 * N ≤ 3 * (m * Y) ^ 2) (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) (σ : ℕ → H → B × α) (h₀ : H) :
    (N : ℝ) / 4 ≤ ∫ t, (told Q f N (b h₀) - earn (lives (at' hm hY hf ha Q t) b nx) σ N h₀) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have one : ∀ i, (N : ℝ) / (2 * m) ≤ ∫ t, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ ∂even m := fun i => by
    have h1 := circle_any hm hY hf ha (Q := Q) (b := b) (nx := nx) (N := N) (D := 4 / m) (by positivity) (by field_simp; exact le_rfl) σ h₀ i
    set J := ∫ t, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ ∂even m
    have J0 : 0 ≤ J := integral_nonneg fun t => toll_nn (fun _ _ => off_nonneg _ _ _) _ _
    have h2 : (N : ℝ) * (4 / m) * (4 / m / (12 * Y ^ 2)) ≤ 1 := by
      rw [show (N : ℝ) * (4 / m) * (4 / m / (12 * Y ^ 2)) = 4 * N / (3 * (m * Y) ^ 2) by field_simp; ring, div_le_one (by positivity)]; exact hN
    have h3 := mul_le_mul_of_nonneg_right h2 J0
    have h4 : (N : ℝ) * (4 / m) / 4 = 2 * (N / (2 * m)) := by field_simp
    rw [h4] at h1; linarith
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => one i
  have co : ∀ i, Continuous fun t => toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ := fun i =>
    toll_cont hm hY hf ha σ (fun n h => by unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)) N h₀
  rw [← integral_finsetSum _ fun i _ => fine (co i)] at h1
  have h2 : ∫ t, 1 / 2 * ∑ i, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ ∂even m ≤ ∫ t, (told Q f N (b h₀) - earn (lives (at' hm hY hf ha Q t) b nx) σ N h₀) ∂even m := by
    have cs : Continuous fun t => ∑ i, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ := continuous_finsetSum _ fun i _ => co i
    refine integral_mono (fine (continuous_const.mul cs)) (fine (continuous_const.sub (earn_cont hm hY hf ha σ N h₀))) fun t => ?_
    have h3 := short hY hf (dir_sq hm t).le ha hb σ N h₀
    have e1 : (fun n h => (aim (σ n h).2 - dir t) ⬝ᵥ (aim (σ n h).2 - dir t) / 2) = fun (n : ℕ) (h : H) => 1 / 2 * ∑ i, off (aim (σ n h).2) t i := by funext n h; rw [off_sum]; ring
    rw [e1, toll_mul, toll_sum] at h3
    change earn (lives (at' hm hY hf ha Q t) b nx) σ N h₀ + _ ≤ _ at h3
    simp only; unfold at'; unfold at' at h3; linarith
  rw [integral_const_mul] at h2
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  have e : (m : ℝ) * (N / (2 * m)) = N / 2 := by field_simp
  rw [e] at h1; linarith

/-- Who steers by `f` loses 2 an act at most, wherever it aims. -/
lemma steers {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v ≤ 1) (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) {σ : ℕ → H → B × α} (hσ : ∀ n h, (σ n h).1 = pick Q f n (b h)) : ∀ n h, told Q f n (b h) - earn (lives (world Q hY hf hv ha) b nx) σ n h ≤ 2 * n
  | 0, h => by simp [told, plan, earn]
  | n + 1, h => by
    set W := world Q hY hf hv ha
    set a := σ n h with hadef
    have h3 : ∑ o, W.p (b h) a o * W.pay (b h) a o = f (b h) a.1 + aim a.2 ⬝ᵥ v := mean_pay hY hf hv ha _ _
    have h2 := W.moves (b h) a (told Q f n)
    have h1 : ∑ o, W.p (b h) a o * (told Q f n (W.come (b h) a o) - 2 * n) ≤ ∑ o, W.p (b h) a o * earn (lives W b nx) σ n (nx h a o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by have := steers hv hb hσ n (nx h a o); rw [hb] at this; change told Q f n (Q.go (b h) a.1 o.1) - _ ≤ _; linarith) (W.nn _ _ _)
    have h4 := (abs_le.1 (aim_le hf hv ha a.2)).1
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, W.one] at h1
    rw [h2] at h1
    rw [earn, told, HeldPlan.plan_pick, ← hσ n h]
    change _ - ∑ o, W.p (b h) a o * (W.pay (b h) a o + earn (lives W b nx) σ n (nx h a o)) ≤ _
    simp only [body, told, mul_add, sum_add_distrib, ← sum_mul, Q.one, h3] at h1 ⊢
    push_cast; linarith

/-- **`ratio` for lives of any length.** -/
theorem ratio_all {f : G → B → ℝ} (hm : 0 < m) (hY : 2 ≤ Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (N : ℕ) {b : H → G} {nx : H → B × Ball (Fin m × Bool) → X × Bool → H} (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) (σ : ℕ → H → B × Ball (Fin m × Bool)) (h₀ : H) (t : Fin m → Circle) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    told Q f N (b h₀) - earn (lives (at' hm (two_pos.trans_le hY) hf ball_ok Q t) Prod.fst (note Q f Y (⌈Y * √N⌉₊ * Fintype.card (Fin m × Bool)))) (asks Q f (⌈Y * √N⌉₊ * Fintype.card (Fin m × Bool))) N (b h₀, 0, 0) ≤
      43 * ∫ t, (told Q f N (b h₀) - earn (lives (at' hm (two_pos.trans_le hY) hf ball_ok Q t) b nx) σ N h₀) ∂even m := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  rcases le_total (3 * (m * Y) ^ 2) (4 * (N : ℝ)) with h | h
  · exact ratio hm hY hf h hb σ h₀ t
  · have h1 := floor_short hm (two_pos.trans_le hY) hf ball_ok h hb σ h₀
    have h2 := steers (two_pos.trans_le hY) hf ball_ok (dir_sq hm t).le (b := Prod.fst) (nx := note Q f Y (⌈Y * √N⌉₊ * Fintype.card (Fin m × Bool))) (fun _ _ _ => rfl) (σ := asks Q f (⌈Y * √N⌉₊ * Fintype.card (Fin m × Bool))) (fun _ _ => rfl) N (b h₀, 0, 0)
    have h3 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
    refine h2.trans ?_; linarith
end Round

/-! ### The aim moves the body -/

section Moved
open MeasureTheory
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map Unit Unit X} {go : G → U → X → G} {φ : G → U → Ball (Fin m × Bool)} {Y : ℝ}

lemma none_pays (hY : 2 ≤ Y) : ∀ (_ _ : Unit), |(0 : ℝ)| ≤ Y / 2 - 1 := fun _ _ => by rw [abs_zero]; linarith

/-- **A life in which the act moves the body and the place decides what is aimed at.** The mean pay is `φ(place, act) · v`, seen as `± Y`. -/
noncomputable def there (hm : 0 < m) (hY : 2 ≤ Y) (Q : Map Unit Unit X) (φ : G → U → Ball (Fin m × Bool)) (t : Fin m → Circle) (b : H → G) (nx : H → U → X × Bool → H) : Life H U (X × Bool) :=
  ⟨fun h u => (at' hm (two_pos.trans_le hY) (none_pays hY) ball_ok Q t).p () ((), φ (b h) u), nx, fun _ _ o => if o.2 then Y else -Y, fun _ _ _ => World.nn _ _ _ _, fun _ _ => World.one _ _ _⟩

lemma both_ok : ∀ a : U × Ball (Fin m × Bool), a.2.1 ⬝ᵥ a.2.1 ≤ 1 := fun a => a.2.2

/-- It is a life of the old class with the aim read off the place and the act. -/
lemma there_same (hm : 0 < m) (hY : 2 ≤ Y) (t : Fin m → Circle) (b : H → G) (nx : H → U → X × Bool → H) (σ : ℕ → H → U) : ∀ n h,
    earn (there hm hY Q φ t b nx) σ n h = earn (lives (at' hm (two_pos.trans_le hY) (none_pays hY) both_ok Q t) (fun _ => ()) fun h a o => nx h a.2.1 o) (fun n h => ((), σ n h, φ (b h) (σ n h))) n h
  | 0, _ => rfl
  | n + 1, h => by
    rw [earn, earn]; refine sum_congr rfl fun o _ => ?_
    have := there_same hm hY t b nx σ n (nx h (σ n h) o)
    change _ * (_ + earn _ σ n (nx h (σ n h) o)) = _ * (_ + earn _ _ n (nx h (σ n h) o))
    rw [this]; rfl

lemma told_none : ∀ n g, told Q (fun _ _ => (0 : ℝ)) n g = n := fun n g => by
  have : ∀ n g, plan Q (fun _ _ => (0 : ℝ)) n g = 0 := fun n => by
    induction n with
    | zero => intro g; rfl
    | succ n ih => intro g; rw [HeldPlan.plan_pick]; simp [ih]
  rw [told, this, zero_add]

/-- **The floor stands where the aim moves the body**: any known moves (a draw of a known law and any map of place, act and draw), any known keys of length 1 at most, any agent on any record that keeps the place. Against 1 an act. -/
theorem floor_moved (hm : 0 < m) (hY : 2 ≤ Y) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (h₀ : H) :
    √3 / 8 * m * Y * √N ≤ ∫ t, ((N : ℝ) - earn (there hm hY Q φ t b nx) σ N h₀) ∂even m := by
  have h1 := floor hm (two_pos.trans_le hY) (none_pays hY) both_ok hN (Q := Q) (b := fun _ => ()) (nx := fun h a o => nx h a.2.1 o) (fun _ _ _ => rfl) (fun n h => ((), σ n h, φ (b h) (σ n h))) h₀
  simp only [told_none] at h1
  simp only [there_same]; exact h1
end Moved

section Visits
open MeasureTheory
variable {G U X : Type*} [Fintype X] {m : ℕ} {Q : Map Unit Unit X} {go : G → U → X → G} {φ : G → U → Ball (Fin m × Bool)} {Y : ℝ}

/-- **Any aim can be gone to and held**, in `τ` acts at most: `T a g` are left from `g`, `way` leads there. -/
structure Goes (go : G → U → X → G) (φ : G → U → Ball (Fin m × Bool)) (way : G → Ball (Fin m × Bool) → U) (T : Ball (Fin m × Bool) → G → ℕ) (τ : ℕ) : Prop where
  most : ∀ a g, T a g ≤ τ
  held : ∀ a g, T a g = 0 → φ g (way g a) = a ∧ ∀ x, T a (go g (way g a) x) = 0
  nearer : ∀ a g, T a g ≠ 0 → ∀ x, T a (go g (way g a) x) + 1 ≤ T a g

variable {way : G → Ball (Fin m × Bool) → U} {T : Ball (Fin m × Bool) → G → ℕ} {τ : ℕ} [Nonempty (Fin m × Bool)]

/-- The number asked for with the `l`-th question: `r` to one, then to the next. -/
noncomputable def ax (m r l : ℕ) [Nonempty (Fin m × Bool)] : Ball (Fin m × Bool) := axis (l / r)

/-- Where it wants to be. -/
noncomputable def aimed (r : ℕ) (l : ℕ) (S : Fin m × Bool → ℝ) : Ball (Fin m × Bool) := if l < r * Fintype.card (Fin m × Bool) then ax m r l else unit S

/-- Its record: the place, how many questions were asked, one sum for each number. On the way nothing is written. -/
noncomputable def jot (go : G → U → X → G) (T : Ball (Fin m × Bool) → G → ℕ) (Y : ℝ) (r : ℕ) (h : G × ℕ × (Fin m × Bool → ℝ)) (u : U) (o : X × Bool) : G × ℕ × (Fin m × Bool → ℝ) :=
  if h.2.1 < r * Fintype.card (Fin m × Bool) ∧ T (ax m r h.2.1) h.1 = 0 then (go h.1 u o.1, h.2.1 + 1, h.2.2 + (if o.2 then Y else -Y) • (ax m r h.2.1).1) else (go h.1 u o.1, h.2.1, h.2.2)

/-- **The agent.** It goes to where the first number can be asked for, asks `r` times, goes on to the next, and at last to where its sums point, and stays. -/
noncomputable def visits (way : G → Ball (Fin m × Bool) → U) (r : ℕ) : ℕ → G × ℕ × (Fin m × Bool → ℝ) → U := fun _ h => way h.1 (aimed r h.2.1 h.2.2)

noncomputable def gained (v : Fin m × Bool → ℝ) (r l : ℕ) : Fin m × Bool → ℝ := ∑ s ∈ range l, v (turnOf _ (s / r)) • Pi.single (turnOf _ (s / r)) 1

lemma gained_all (v : Fin m × Bool → ℝ) {r : ℕ} (hr : 0 < r) : gained v r (r * Fintype.card (Fin m × Bool)) = (r : ℝ) • v := by
  have h1 : ∀ j, gained v r (r * j) = (r : ℝ) • goal v j := fun j => by
    induction j with
    | zero => simp [gained, goal]
    | succ j ih =>
      rw [gained, Nat.mul_succ, sum_range_add, ← gained, ih, goal, goal, sum_range_succ, smul_add]
      congr 1
      rw [sum_congr rfl fun x hx => by rw [show (r * j + x) / r = j by rw [Nat.mul_add_div hr, Nat.div_eq_of_lt (mem_range.1 hx), add_zero]]]
      rw [sum_const, card_range, ← Nat.cast_smul_eq_nsmul ℝ]
  rw [h1]; have := goal_round v 1; rw [one_mul] at this; rw [this]; simp

/-- Acts still to be spent on the way. -/
noncomputable def togo (T : Ball (Fin m × Bool) → G → ℕ) (τ r : ℕ) (h : G × ℕ × (Fin m × Bool → ℝ)) : ℕ := T (aimed r h.2.1 h.2.2) h.1 + if h.2.1 < r * Fintype.card (Fin m × Bool) then τ * (Fintype.card (Fin m × Bool) - h.2.1 / r) else 0

lemma pays (hm : 0 < m) (hY : 2 ≤ Y) (t : Fin m → Circle) (g : G) (u : U) : ∑ o, (at' hm (two_pos.trans_le hY) (none_pays hY) ball_ok Q t).p () ((), φ g u) o * (if o.2 then Y else -Y) = (φ g u).1 ⬝ᵥ dir t := by
  have := mean_pay (Q := Q) (two_pos.trans_le hY) (none_pays hY) (dir_sq hm t).le ball_ok () ((), φ g u)
  rw [zero_add] at this; exact this

/-- **What it loses**, in every world, against 1 an act. -/
theorem visits_loss (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) {r : ℕ} (hr : 0 < r) (t : Fin m → Circle) : ∀ (n : ℕ) h, h.2.1 ≤ r * Fintype.card (Fin m × Bool) →
    (n : ℝ) - earn (there hm hY Q φ t Prod.fst (jot go T Y r)) (visits way r) n h ≤
      2 * ((r * Fintype.card (Fin m × Bool) : ℕ) - h.2.1 : ℝ) + 2 * togo T τ r h + n * (2 / (r : ℝ) ^ 2 * ((h.2.2 - gained (dir t) r h.2.1) ⬝ᵥ (h.2.2 - gained (dir t) r h.2.1) + ((r * Fintype.card (Fin m × Bool) : ℕ) - h.2.1 : ℝ) * Y ^ 2)) := by
  have hr' : (0 : ℝ) < r := Nat.cast_pos.2 hr
  set d := Fintype.card (Fin m × Bool) with hd
  set n₀ := r * d with hn₀
  set v := dir t with hv
  have v1 : v ⬝ᵥ v = 1 := dir_sq hm t
  intro n
  induction n with
  | zero =>
    intro h hl
    have : (h.2.1 : ℝ) ≤ n₀ := by exact_mod_cast hl
    simp only [earn]; push_cast
    have : (0 : ℝ) ≤ togo T τ r h := Nat.cast_nonneg _
    linarith
  | succ n ih =>
    rintro ⟨g, l, S⟩ hl
    simp only at hl ⊢
    set a := aimed r l S with ha
    set u := way g a with hu
    set p := (at' hm (two_pos.trans_le hY) (none_pays hY) ball_ok Q t).p () ((), φ g u) with hp
    set L := there hm hY Q φ t Prod.fst (jot go T Y r) with hL
    have pn : ∀ o, 0 ≤ p o := World.nn _ _ _
    have p1 : ∑ o, p o = 1 := World.one _ _ _
    have hpay : ∑ o, p o * (if o.2 then Y else -Y) = (φ g u).1 ⬝ᵥ v := pays hm hY t g u
    have bd := abs_le.1 (aim_le (f := fun (_ _ : Unit) => (0 : ℝ)) (Y := 2) (aim := fun a : Ball (Fin m × Bool) => a.1) (by simp) v1.le (fun a => a.2) (φ g u))
    have e1 : ((n + 1 : ℕ) : ℝ) - earn L (visits way r) (n + 1) (g, l, S) = (1 - (φ g u).1 ⬝ᵥ v) + ∑ o, p o * ((n : ℝ) - earn L (visits way r) n (jot go T Y r (g, l, S) u o)) := by
      rw [earn]
      change _ - ∑ o, p o * ((if o.2 then Y else -Y) + earn L (visits way r) n (jot go T Y r (g, l, S) u o)) = _
      simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, hpay, ← sum_mul, p1]; push_cast; ring
    rw [e1]
    have hl' : (l : ℝ) ≤ n₀ := by exact_mod_cast hl
    set E := (S - gained v r l) ⬝ᵥ (S - gained v r l) + ((n₀ : ℝ) - l) * Y ^ 2 with hE
    have E0 : 0 ≤ E := add_nonneg (dot_nonneg _) (mul_nonneg (by linarith) (sq_nonneg _))
    have cE : 0 ≤ 2 / (r : ℝ) ^ 2 * E := by positivity
    by_cases hT : T a g = 0
    · obtain ⟨hφ, hstay⟩ := K.held a g hT
      rw [← hu] at hφ hstay
      rcases hl.lt_or_eq with hlt | heq
      · -- it asks
        have hax : a = ax m r l := by rw [ha, aimed]; exact ite_eq_left hlt
        set x := (ax m r l).1 with hx
        have x1 : x ⬝ᵥ x = 1 := by simp [hx, ax, axis]
        have xv : x ⬝ᵥ v = v (turnOf _ (l / r)) := by simp [hx, ax, axis]
        rw [hφ, hax, ← hx] at hpay
        have en : ∀ o, jot go T Y r (g, l, S) u o = (go g u o.1, l + 1, S + (if o.2 then Y else -Y) • x) := fun o => by
          simp only [jot]; rw [ite_eq_left ⟨hlt, by rw [← hax]; exact hT⟩]
        have eg : gained v r (l + 1) = gained v r l + (x ⬝ᵥ v) • x := by rw [gained, sum_range_succ, ← gained, xv]; rfl
        set e := S - gained v r l with he
        have hld : l / r < d := by rw [Nat.div_lt_iff_lt_mul hr, mul_comm]; exact hlt
        have less : ∀ o : X × Bool, togo T τ r (go g u o.1, l + 1, S + (if o.2 then Y else -Y) • x) ≤ togo T τ r (g, l, S) := fun o => by
          simp only [togo]
          rw [show (if l < r * d then τ * (d - l / r) else 0) = τ * (d - l / r) from ite_eq_left hlt]
          have q1 : τ ≤ τ * (d - l / r) := Nat.le_mul_of_pos_right _ (by omega)
          by_cases h2 : l + 1 < r * d
          · rw [show (if l + 1 < r * d then τ * (d - (l + 1) / r) else 0) = τ * (d - (l + 1) / r) from ite_eq_left h2]
            rcases Nat.lt_or_ge (l / r) ((l + 1) / r) with h3 | h3
            · have h4 := K.most (aimed r (l + 1) (S + (if o.2 then Y else -Y) • x)) (go g u o.1)
              have h5 : τ * (d - (l + 1) / r) + τ ≤ τ * (d - l / r) := by
                rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ (by omega)
              omega
            · have h4 : (l + 1) / r = l / r := le_antisymm h3 (Nat.div_le_div_right (Nat.le_succ l))
              have h5 : aimed r (l + 1) (S + (if o.2 then Y else -Y) • x) = a := by
                rw [hax, aimed]; rw [ite_eq_left h2, ax, ax, h4]
              rw [h5, hstay, h4]; omega
          · rw [show (if l + 1 < r * d then τ * (d - (l + 1) / r) else 0) = 0 from ite_eq_right h2]
            have h4 := K.most (aimed r (l + 1) (S + (if o.2 then Y else -Y) • x)) (go g u o.1)
            omega
        set R := (togo T τ r (g, l, S) : ℝ) with hR
        have h1 : ∀ o, (n : ℝ) - earn L (visits way r) n (jot go T Y r (g, l, S) u o) ≤
            (2 * ((n₀ : ℝ) - (l + 1)) + 2 * R + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) + n * (2 / (r : ℝ) ^ 2) * (2 * (e ⬝ᵥ x) * ((if o.2 then Y else -Y) - x ⬝ᵥ v) + ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2) := fun o => by
          have h2 := ih (go g u o.1, l + 1, S + (if o.2 then Y else -Y) • x) hlt
          rw [en]
          have h3 : (togo T τ r (go g u o.1, l + 1, S + (if o.2 then Y else -Y) • x) : ℝ) ≤ R := by rw [hR]; exact_mod_cast less o
          have e2 : S + (if o.2 then Y else -Y) • x - gained v r (l + 1) = e + ((if o.2 then Y else -Y) - x ⬝ᵥ v) • x := by rw [eg, he]; ext j; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
          simp only [e2] at h2
          simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, x1, dotProduct_comm x e] at h2
          push_cast at h2; linarith
        have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (pn o)
        have v2 : ∑ o, p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v) = 0 := by simp only [mul_sub, sum_sub_distrib, hpay, ← sum_mul, p1]; ring
        have v3 : ∑ o, p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2 ≤ Y ^ 2 := by
          have e3 : ∀ o : X × Bool, p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2 = p o * Y ^ 2 - 2 * (x ⬝ᵥ v) * (p o * (if o.2 then Y else -Y)) + p o * (x ⬝ᵥ v) ^ 2 := fun o => by split_ifs <;> ring
          simp only [e3, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, p1, hpay]; nlinarith [sq_nonneg (x ⬝ᵥ v)]
        have e4 : ∀ c₁ c₂ c₃ : ℝ, ∑ o, p o * (c₁ + c₂ * (2 * c₃ * ((if o.2 then Y else -Y) - x ⬝ᵥ v) + ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2)) = c₁ + c₂ * (2 * c₃ * ∑ o, p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v) + ∑ o, p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2) := fun c₁ c₂ c₃ => by
          have : ∀ o : X × Bool, p o * (c₁ + c₂ * (2 * c₃ * ((if o.2 then Y else -Y) - x ⬝ᵥ v) + ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2)) = p o * c₁ + c₂ * (2 * c₃) * (p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v)) + c₂ * (p o * ((if o.2 then Y else -Y) - x ⬝ᵥ v) ^ 2) := fun o => by ring
          simp only [this, sum_add_distrib, ← mul_sum, ← sum_mul, p1]; ring
        rw [e4, v2] at h2
        have h3 := mul_le_mul_of_nonneg_left v3 (by positivity : 0 ≤ n * (2 / (r : ℝ) ^ 2))
        have h4 : (1 : ℝ) - (φ g u).1 ⬝ᵥ v ≤ 2 := by linarith [bd.1]
        push_cast; rw [hE] at cE
        linarith
      · -- it has asked
        have hau : a = unit S := by rw [ha, aimed]; exact ite_eq_right heq.not_lt
        have en : ∀ o, jot go T Y r (g, l, S) u o = (go g u o.1, l, S) := fun o => by simp only [jot]; rw [ite_eq_right fun h => heq.not_lt h.1]
        have h1 : ∀ o, (n : ℝ) - earn L (visits way r) n (jot go T Y r (g, l, S) u o) ≤ n * (2 / (r : ℝ) ^ 2 * E) := fun o => by
          have h2 := ih (go g u o.1, l, S) hl
          rw [en]
          have h3 : togo T τ r (go g u o.1, l, S) = 0 := by simp only [togo]; rw [← ha, hstay, ite_eq_right heq.not_lt]
          rw [h3] at h2; simp only [heq] at h2 hE ⊢; rw [hE]; push_cast at h2 ⊢; linarith
        have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (pn o)
        rw [← sum_mul, p1, one_mul] at h2
        have h3 := unit_near hr' v1 S
        rw [← hau, ← hφ, ← gained_all v hr] at h3
        change _ ≤ 2 / (r : ℝ) ^ 2 * ((S - gained v r n₀) ⬝ᵥ (S - gained v r n₀)) at h3
        have h5 : (S - gained v r n₀) ⬝ᵥ (S - gained v r n₀) ≤ E := by rw [hE, heq, sub_self, zero_mul, add_zero]
        have h6 := h3.trans (mul_le_mul_of_nonneg_left h5 (by positivity))
        have h7 : (0 : ℝ) ≤ togo T τ r (g, l, S) := Nat.cast_nonneg _
        push_cast; linarith
    · -- it is on its way
      have en : ∀ o, jot go T Y r (g, l, S) u o = (go g u o.1, l, S) := fun o => by
        simp only [jot]; rw [ite_eq_right fun h => hT (by rw [ha, aimed, ite_eq_left h.1]; exact h.2)]
      have h1 : ∀ o, (n : ℝ) - earn L (visits way r) n (jot go T Y r (g, l, S) u o) ≤ 2 * ((n₀ : ℝ) - l) + 2 * ((togo T τ r (g, l, S) : ℝ) - 1) + n * (2 / (r : ℝ) ^ 2 * E) := fun o => by
        have h2 := ih (go g u o.1, l, S) hl
        rw [en]
        have h3 : togo T τ r (go g u o.1, l, S) + 1 ≤ togo T τ r (g, l, S) := by
          have := K.nearer a g hT o.1
          rw [← hu] at this
          simp only [togo]; rw [← ha]; omega
        have h4 : (togo T τ r (go g u o.1, l, S) : ℝ) + 1 ≤ togo T τ r (g, l, S) := by exact_mod_cast h3
        simp only at h2; linarith
      have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (pn o)
      rw [← sum_mul, p1, one_mul] at h2
      have h4 : (1 : ℝ) - (φ g u).1 ⬝ᵥ v ≤ 2 := by linarith [bd.1]
      push_cast; linarith

/-- With `Y √N` questions to each number: `4 d Y √N + 2 d`, and `d + 1` ways of `τ` acts, 2 each. -/
theorem visits_most (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) (t : Fin m → Circle) {N : ℕ} (hN : 0 < N) (g₀ : G) :
    (N : ℝ) - earn (there hm hY Q φ t Prod.fst (jot go T Y ⌈Y * √N⌉₊)) (visits way ⌈Y * √N⌉₊) N (g₀, 0, 0) ≤
      4 * Fintype.card (Fin m × Bool) * (Y * √N) + 2 * Fintype.card (Fin m × Bool) + 2 * τ * (Fintype.card (Fin m × Bool) + 1) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hx : 0 < Y * √N := mul_pos (by linarith) (Real.sqrt_pos.2 hN')
  have hx2 : (Y * √N) ^ 2 = N * Y ^ 2 := by rw [mul_pow, Real.sq_sqrt hN'.le]; ring
  have hr : 0 < ⌈Y * √N⌉₊ := Nat.ceil_pos.2 hx
  have h1 := visits_loss (Q := Q) hm hY K hr t N (g₀, 0, 0) (Nat.zero_le _)
  have h0 : (togo T τ ⌈Y * √N⌉₊ (g₀, 0, 0) : ℝ) ≤ τ * (Fintype.card (Fin m × Bool) + 1) := by
    have : togo T τ ⌈Y * √N⌉₊ (g₀, 0, 0) ≤ τ * (Fintype.card (Fin m × Bool) + 1) := by
      have := K.most (aimed ⌈Y * √N⌉₊ 0 0) g₀
      simp only [togo, Nat.zero_div, Nat.sub_zero]; split_ifs <;> nlinarith
    exact_mod_cast this
  have r1 := Nat.le_ceil (Y * √N)
  have r2 := (Nat.ceil_lt_add_one hx.le).le
  set r := (⌈Y * √N⌉₊ : ℝ) with hrd
  have r0 : 0 < r := hx.trans_le r1
  simp only [gained, range_zero, sum_empty, sub_zero, dotProduct_zero, zero_add] at h1
  push_cast at h1
  rw [← hrd] at h1
  refine h1.trans ?_
  have hd : (0 : ℝ) ≤ Fintype.card (Fin m × Bool) := Nat.cast_nonneg _
  have e1 : (N : ℝ) * (2 / r ^ 2 * ((r * Fintype.card (Fin m × Bool) - 0) * Y ^ 2)) = 2 * Fintype.card (Fin m × Bool) * ((Y * √N) ^ 2 / r) := by rw [hx2]; field_simp; ring
  have e2 : (Y * √N) ^ 2 / r ≤ Y * √N := by rw [div_le_iff₀ r0, sq]; exact mul_le_mul_of_nonneg_left r1 hx.le
  rw [e1]
  have := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ 2 * (Fintype.card (Fin m × Bool) : ℝ))
  have := mul_le_mul_of_nonneg_left r2 (by positivity : 0 ≤ 2 * (Fintype.card (Fin m × Bool) : ℝ))
  linarith

/-- Who is told `v` goes there and stays: 1 an act, but for `2 τ`. -/
theorem knows (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) (t : Fin m → Circle) {H : Type*} {b : H → G} {nx : H → U → X × Bool → H} (hb : ∀ h u o, b (nx h u o) = go (b h) u o.1) (n : ℕ) (h : H) :
    (n : ℝ) - 2 * τ ≤ earn (there hm hY Q φ t b nx) (fun _ h => way (b h) ⟨dir t, (dir_sq hm t).le⟩) n h := by
  set a : Ball (Fin m × Bool) := ⟨dir t, (dir_sq hm t).le⟩ with ha
  have key : ∀ (n : ℕ) h, (n : ℝ) - 2 * T a (b h) ≤ earn (there hm hY Q φ t b nx) (fun _ h => way (b h) a) n h := fun n => by
    induction n with
    | zero => intro h; simp [earn]
    | succ n ih =>
      intro h
      set u := way (b h) a with hu
      set p := (at' hm (two_pos.trans_le hY) (none_pays hY) ball_ok Q t).p () ((), φ (b h) u) with hp
      have pn : ∀ o, 0 ≤ p o := World.nn _ _ _
      have p1 : ∑ o, p o = 1 := World.one _ _ _
      have hpay : ∑ o, p o * (if o.2 then Y else -Y) = (φ (b h) u).1 ⬝ᵥ dir t := pays hm hY t (b h) u
      rw [earn]
      change _ ≤ ∑ o, p o * ((if o.2 then Y else -Y) + earn (there hm hY Q φ t b nx) (fun _ h => way (b h) a) n (nx h u o))
      simp only [mul_add, sum_add_distrib, hpay]
      have low : ∀ c : ℝ, (∀ o : X × Bool, c ≤ (n : ℝ) - 2 * T a (go (b h) u o.1)) → c ≤ ∑ o, p o * earn (there hm hY Q φ t b nx) (fun _ h => way (b h) a) n (nx h u o) := fun c hc => by
        calc c = ∑ o, p o * c := by rw [← sum_mul, p1, one_mul]
          _ ≤ _ := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ((hc o).trans (by have := ih (nx h u o); rwa [hb] at this)) (pn o)
      by_cases hT : T a (b h) = 0
      · obtain ⟨h1, h2⟩ := K.held a _ hT
        have h3 := low n fun o => by rw [hu, h2]; simp
        rw [hu, h1, hT]; rw [hu] at h3
        have h4 : a.1 ⬝ᵥ dir t = 1 := dir_sq hm t
        rw [h4]; push_cast; linarith
      · have h3 := low (n + 2 - 2 * T a (b h)) fun o => by
          have h5 : (T a (go (b h) u o.1) : ℝ) + 1 ≤ T a (b h) := by exact_mod_cast K.nearer a _ hT o.1
          linarith
        have bd := abs_le.1 (aim_le (f := fun (_ _ : Unit) => (0 : ℝ)) (Y := 2) (aim := fun a : Ball (Fin m × Bool) => a.1) (by simp) (dir_sq hm t).le (fun a => a.2) (φ (b h) u))
        push_cast; linarith [bd.1]
  have h1 := key n h
  have h2 : (T a (b h) : ℝ) ≤ τ := by exact_mod_cast K.most a (b h)
  linarith

/-- **Near Bayes where the aim moves the body**: any known body in which each aim can be gone to and held in `τ ≤ Y √N` acts. One agent, told nothing of `v`, loses in every world at most 71 times what any agent loses in the mean, against 1 an act. -/
theorem ratio_moved (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) (hτ : τ ≤ Y * √N) {H : Type*} {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (h₀ : H) (t : Fin m → Circle) :
    (N : ℝ) - earn (there hm hY Q φ t Prod.fst (jot go T Y ⌈Y * √N⌉₊)) (visits way ⌈Y * √N⌉₊) N (b h₀, 0, 0) ≤ 71 * ∫ t, ((N : ℝ) - earn (there hm hY Q φ t b nx) σ N h₀) ∂even m := by
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hN0 : (0 : ℝ) < N := by have : 0 < 3 * (m * Y) ^ 2 := by positivity
                               linarith
  have h1 := floor_moved (Q := Q) (φ := φ) (b := b) (nx := nx) hm hY hN σ h₀
  have h2 := visits_most (Q := Q) hm hY K t (by exact_mod_cast hN0) (b h₀)
  refine h2.trans ?_
  have h3 : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp; ring
  rw [h3]
  have h4 : 3.46 ≤ Y * √N := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt hN0.le]
    have e1 : 2 ≤ m * Y := by nlinarith
    have e2 : 3 ≤ (N : ℝ) := by nlinarith
    nlinarith
  have h5 : 1.73 ≤ √(3 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)
  have h6 : √3 / 8 * m * Y * √N = √3 / 8 * (m * (Y * √N)) := by ring
  rw [h6] at h1
  set x := Y * √N
  have h7 : 0 ≤ m * x := by positivity
  have h8 : (m : ℝ) * 3.46 ≤ m * x := by gcongr
  have h9 := mul_le_mul_of_nonneg_right h5 h7
  have h10 : (τ : ℝ) * (2 * m + 1) ≤ x * (3 * m) := mul_le_mul hτ (by linarith) (by positivity) (by linarith)
  linarith
end Visits

/-- A body for it: the place is the aim last named, it pays, and an act names the next. -/
def named (m : ℕ) : Ball (Fin m × Bool) → Ball (Fin m × Bool) → Unit → Ball (Fin m × Bool) := fun _ u _ => u

open Classical in
theorem later (m : ℕ) : Goes (named m) (fun g _ => g) (fun _ a => a) (fun a g => if g = a then 0 else 1) 1 where
  most a g := by split_ifs <;> omega
  held a g h := by
    by_cases hg : g = a
    · exact ⟨hg, fun _ => by simp [named]⟩
    · simp [hg] at h
  nearer a g h x := by
    by_cases hg : g = a
    · simp [hg] at h
    · simp [named, hg]

end Checks
end NearBest
end Bamdp

#print axioms Bamdp.NearBest.Checks.no_pay
#print axioms Bamdp.NearBest.Checks.floor_short
#print axioms Bamdp.NearBest.Checks.ratio_all
#print axioms Bamdp.NearBest.Checks.floor_moved
#print axioms Bamdp.NearBest.Checks.visits_most
#print axioms Bamdp.NearBest.Checks.knows
#print axioms Bamdp.NearBest.Checks.ratio_moved
#print axioms Bamdp.NearBest.Checks.later
