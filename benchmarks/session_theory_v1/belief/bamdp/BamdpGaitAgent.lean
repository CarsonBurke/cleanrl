import BamdpGait

/-!
# One agent for a gait, whatever its swing shows

`BamdpGait` has two agents: one that asks and then holds (right where no swing shows), one that only reads its swing (right where it shows everywhere). Here one agent does both, on one kind of body, and is within a constant of any agent for every size of the swing, 0 included, and every length of life. Setting as there: moves known, a pay linear in the key, seen as `Y` or `- Y`, `v` from the prior of `BamdpNearBest` with `m` circles.

**The body** (`Road`). It goes by strides, a turn forth and a turn back, keys `(1 + p) a + s e` and `(1 - p) a - s e`: `a` the aim, `p` a surge along it, `s e` a lean to one side `e` of a circle that comes whatever the aim. A round is a stride for each side of one circle. Circles, leans and surges are lists, any and uneven, told ahead. `p = 0` with aims free at each turn: the wheel (`wheels`). `s = 0`: the body that surges (`surges`).

**What living shows for nothing** (`floor_circle`): only that part of a key that goes across its own part in the ball. For keys `c α + w`, `|c| ≤ ℓ`, and `O` what the acts of any agent are off on a circle, squared, in the mean over the prior:
`O ≥ ∑_{J < N} (3/32) Y² / (ℓ² O + (3/16) m Y² + F J)`, `F J` the sum of `|w|²` on that circle over `J` acts.
Here `w` is the lean. A surge is in `ℓ` and not in `F`, so it keeps the root (`BamdpGait.floor` counts it as shown, and is too low there).

**The agent** (`agent`, `plan`). First rounds that ask, `stop i` for circle `i`: the aim is each side for a stride. Then it lives: aims at `v` as the sums have it, and never asks again. One sum for each number, all pays into it from the first to the last, asked or not, weighed so that over a stride the aim falls out (`err_step`). `stop i` makes
`cost i n = 8 n + ∑_{J < N} 14 Y² / (m Y² + 2 n + 2 seen i)`
cheapest, `seen i` the leans to circle `i` till then, squared and summed: ask while a round of asking saves more than it costs.

**The two sides.** In every world of the prior the agent lacks at most `∑_i cost i (stop i)` (`agent_most`). Any agent, any record, lacks at least `1/614` of it in the mean (`any_least`). So `one_agent`: 614; in pay `one_pay`: 614 and `615 (1 + S)` beside, `S` the largest lean. `wheel_one`, `surge_one`: the two bodies.
By hand, for the wheel with lean `s`: `stop` is about the lesser of `Y √N` and `m Y² / s²`, less about `m Y²`, and none if that is below 0.

## Limits
* The swing across the aim is on its own timetable, the same whatever the agent does. If it hangs on the aim or on the place chosen, how much to show oneself is a choice, and `stop` is no list told ahead.
* No chance in the moves. With slips a stride may be cut in two and the aim no longer falls out of the sums.
* Told: `Y`, `N`, the moves, the leans and surges, and that all circles are of one size (`agent_most` is for worlds of the prior).
* Rounds, so both sides of a circle are leant to alike. `|p| ≤ 1`: no turn pushes against its aim.
* 614 is what the proof gives, not what is lost: it is for all sizes at once, and no step was tuned.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace GaitAgent
open Ladder LossyMemory HeldPlan NearBest Gait
open Account hiding off

/-! ### The floor, circle by circle -/

section Circle
open MeasureTheory Complex
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {c : G → U → ℝ} {Y ℓ D : ℝ} {b : H → G} {nx : H → U → X × Bool → H}

lemma off_cont (x : Fin m × Bool → ℝ) (i) : Continuous fun t : Fin m → Circle => off x t i := by
  unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)

/-- What an act tells on circle `i`: `ℓ²` times what its part in the ball is off, and that part of the key that goes across it. -/
noncomputable def tells (φ α : G → U → Fin m × Bool → ℝ) (c : G → U → ℝ) (b : H → G) (ℓ Y D : ℝ) (t : Fin m → Circle) (i : Fin m) (h : H) (u : U) : ℝ :=
  D / (6 * Y ^ 2) * (ℓ ^ 2 * off (α (b h) u) t i + on (φ (b h) u - c (b h) u • α (b h) u) i)

lemma tells_nn (hD : 0 ≤ D) (t : Fin m → Circle) (i) (h : H) (u : U) : 0 ≤ tells φ α c b ℓ Y D t i h u :=
  mul_nonneg (by positivity) (add_nonneg (mul_nonneg (sq_nonneg _) (off_nonneg _ _ _)) (on_nn _ _))

variable (hm : 0 < m) (K : Small φ Y)

/-- `Gait.circle_one` for a key that is `c` times its part in the ball and a rest. -/
lemma circle_two (hc : ∀ g u, |c g u| ≤ ℓ) (hD0 : 0 < D) (hDm : D * m ≤ 4) (σ : ℕ → H → U) (r n : ℕ) (h₀ : H) (i : Fin m) :
    D / 2 ≤ 2 * ∫ t, toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) (r + 1 + n) h₀ ∂even m +
      D * (2 * ∫ t, toll (lifeAt hm K Q b nx t) σ (ere r fun n h => tells φ α c b ℓ Y D t i h (σ n h)) (r + 1 + n) h₀ ∂even m) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hY := K.pos
  obtain ⟨u, hu⟩ := point (mul_nonneg hD0.le hm'.le) hDm
  have hu' : (‖(u : ℂ) - 1‖ / √m) ^ 2 = D := by rw [div_pow, hu, Real.sq_sqrt hm'.le]; field_simp
  set A := fun t => toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) (r + 1 + n) h₀ with hA
  set B := fun t => toll (lifeAt hm K Q b nx t) σ (ere r fun n h => tells φ α c b ℓ Y D t i h (σ n h)) (r + 1 + n) h₀ with hB
  have key : ∀ t, D / 2 ≤ (A t + A (turnBy i u * t)) + D * (B t + B (turnBy i u * t)) := fun t => by
    set t' := turnBy i u * t with ht'
    have both : ∀ (a : Fin m × Bool → ℝ) p q, 0 ≤ p → 0 ≤ q → har p q * (√(off a t i) + √(off a t' i)) ^ 2 ≤ p * off a t i + q * off a t' i := fun a p q hp hq => by
      have := har_sq hp hq (x := √(off a t i)) (y := √(off a t' i))
      rwa [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at this
    have h1 := pair_one (L := lifeAt hm K Q b nx t) (L' := lifeAt hm K Q b nx t') (σ := σ) rfl (e := fun h a => off (α (b h) a) t i) (e' := fun h a => off (α (b h) a) t' i)
      (i := fun h a => tells φ α c b ℓ Y D t i h a) (i' := fun h a => tells φ α c b ℓ Y D t' i h a) (D := D) hD0.le
      (fun _ _ => off_nonneg _ _ _) (fun _ _ => off_nonneg _ _ _) (tells_nn hD0.le t i) (tells_nn hD0.le t' i)
      (fun h a p q hp hq => by
        refine le_trans ?_ (both _ p q hp hq)
        rw [mul_comm]
        exact mul_le_mul_of_nonneg_left (by rw [← hu']; exact pow_le_pow_left₀ (by positivity) (turn_far _ _ _ _) 2) (har_nonneg hp hq))
      (fun h a p q hp hq => by
        set x := φ (b h) a
        set y := α (b h) a
        set κ := c (b h) a
        set s := x ⬝ᵥ dir t / Y with hs
        set s' := x ⬝ᵥ dir t' / Y with hs'
        have e1 : ∑ o, har (p * (lifeAt hm K Q b nx t).p h a o) (q * (lifeAt hm K Q b nx t').p h a o) = har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)) := by
          rw [Fintype.sum_prod_type]
          refine Eq.trans (b := ∑ z, Q.c (b h) a z * (har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)))) (sum_congr rfl fun z _ => ?_) (by rw [← sum_mul, Q.one, one_mul])
          rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
          simp only [lifeAt, life, ite_true, Bool.false_eq_true, ite_false]
          congr 2 <;> ring
        rw [e1]
        refine le_trans ?_ (har_step hp hq (K.one (dir_sq hm t).le (b h) a) (K.one (dir_sq hm t').le (b h) a))
        have g0 := har_nonneg hp hq
        -- the part in the ball
        have g1 : (y ⬝ᵥ dir t - y ⬝ᵥ dir t') ^ 2 ≤ D * (√(off y t i) + √(off y t' i)) ^ 2 / 4 := by
          have h5 : y ⬝ᵥ dir t - y ⬝ᵥ dir t' = (√(off y t' i) - √(off y t i)) * (√(off y t i) + √(off y t' i)) / 2 := by
            rw [turn_dot hm y t i u]
            have e2 := Real.sq_sqrt (off_nonneg y t i)
            have e3 := Real.sq_sqrt (off_nonneg y t' i)
            linarith
          have near : (√(off y t' i) - √(off y t i)) ^ 2 ≤ D := by
            rw [← hu']; exact sq_le_sq' (by linarith [(abs_le.1 (turn_near y t i u)).1]) (abs_le.1 (turn_near y t i u)).2
          rw [h5, div_pow, mul_pow]
          have := mul_le_mul_of_nonneg_right near (sq_nonneg (√(off y t i) + √(off y t' i)))
          linarith
        have g1' : ((κ • y) ⬝ᵥ dir t - (κ • y) ⬝ᵥ dir t') ^ 2 ≤ ℓ ^ 2 * (D * (√(off y t i) + √(off y t' i)) ^ 2 / 4) := by
          rw [smul_dotProduct, smul_dotProduct, ← smul_sub, smul_eq_mul, mul_pow]
          exact mul_le_mul (sq_le_sq' (by linarith [(abs_le.1 (hc (b h) a)).1]) (abs_le.1 (hc (b h) a)).2) g1 (sq_nonneg _) (sq_nonneg _)
        -- the swing
        set w := x - κ • y with hw
        have g2 : (w ⬝ᵥ dir t - w ⬝ᵥ dir t') ^ 2 ≤ D * on w i := by have := turn_sq w t i u; rwa [hu'] at this
        have g3 : (s - s') ^ 2 ≤ (ℓ ^ 2 * (D * (√(off y t i) + √(off y t' i)) ^ 2 / 2) + 2 * (D * on w i)) / Y ^ 2 := by
          have e2 : s - s' = (((κ • y) ⬝ᵥ dir t - (κ • y) ⬝ᵥ dir t') + (w ⬝ᵥ dir t - w ⬝ᵥ dir t')) / Y := by rw [hs, hs', hw, sub_dotProduct, sub_dotProduct]; ring
          rw [e2, div_pow]
          refine div_le_div_of_nonneg_right ?_ (sq_nonneg _)
          nlinarith [sq_nonneg (((κ • y) ⬝ᵥ dir t - (κ • y) ⬝ᵥ dir t') - (w ⬝ᵥ dir t - w ⬝ᵥ dir t'))]
        have g4 := mul_le_mul_of_nonneg_left g3 g0
        have g5 := mul_le_mul_of_nonneg_left (both y p q hp hq) (by positivity : 0 ≤ D / (6 * Y ^ 2) * ℓ ^ 2)
        have g6 := mul_le_mul_of_nonneg_left (har_le hp hq) (mul_nonneg (by positivity : 0 ≤ 2 * D / (3 * Y ^ 2)) (on_nn w i))
        have e4 : har p q * ((ℓ ^ 2 * (D * (√(off y t i) + √(off y t' i)) ^ 2 / 2) + 2 * (D * on w i)) / Y ^ 2) = 3 * (D / (6 * Y ^ 2) * ℓ ^ 2 * (har p q * (√(off y t i) + √(off y t' i)) ^ 2)) + 3 * (2 * D / (3 * Y ^ 2) * on w i * har p q) := by field_simp; ring
        have e5 : 2 * D / (3 * Y ^ 2) * on w i * ((p + q) / 4) = D / (6 * Y ^ 2) * (p * on w i + q * on w i) := by field_simp; ring
        rw [e4] at g4; rw [e5] at g6
        simp only [tells]
        change har p q - (p * (D / (6 * Y ^ 2) * (ℓ ^ 2 * off y t i + on w i)) + q * (D / (6 * Y ^ 2) * (ℓ ^ 2 * off y t' i + on w i))) ≤ _
        linarith) r n h₀ 1 1 zero_le_one zero_le_one
    simp only [har] at h1
    change _ ≤ 1 * A t + 1 * A t' + D * (1 * B t + 1 * B t') at h1
    linarith
  have oc : ∀ (x : Fin m × Bool → ℝ), Continuous fun t : Fin m → Circle => off x t i := fun x => by
    unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)
  have cA : Continuous A := toll_cont hm K σ (e := fun t => only r fun n h => off (α (b h) (σ n h)) t i) (fun n h => by unfold only; split_ifs; exacts [oc _, continuous_const]) _ h₀
  have d : Continuous B := toll_cont hm K σ (e := fun t => ere r fun n h => tells φ α c b ℓ Y D t i h (σ n h)) (fun n h => by unfold ere; split_ifs; exacts [continuous_const.mul ((continuous_const.mul (oc _)).add continuous_const), continuous_const]) _ h₀
  have tc : Continuous fun t => turnBy i u * t := continuous_const.mul continuous_id
  have iA := fine cA
  have iB := fine d
  have iA' : Integrable (fun t => A (turnBy i u * t)) (even m) := fine (cA.comp tc)
  have iB' : Integrable (fun t => B (turnBy i u * t)) (even m) := fine (d.comp tc)
  have h1 : ∫ _, D / 2 ∂even m ≤ ∫ t, ((A t + A (turnBy i u * t)) + D * (B t + B (turnBy i u * t))) ∂even m :=
    integral_mono (integrable_const _) ((iA.add iA').add ((iB.add iB').const_mul D)) key
  rw [integral_add (f := fun t => A t + A (turnBy i u * t)) (g := fun t => D * (B t + B (turnBy i u * t))) (iA.add iA') ((iB.add iB').const_mul D), integral_const_mul, integral_add iA iA', integral_add iB iB',
    integral_mul_left_eq_self A (turnBy i u), integral_mul_left_eq_self B (turnBy i u)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  linarith
/-- How far the acts of a life are off on circle `i`, squared, in the mean over the prior. -/
noncomputable def offs (hm : 0 < m) (K : Small φ Y) (Q : Map G U X) (α : G → U → Fin m × Bool → ℝ) (b : H → G) (nx : H → U → X × Bool → H) (σ : ℕ → H → U) (N : ℕ) (h₀ : H) (i : Fin m) : ℝ :=
  ∫ t, toll (lifeAt hm K Q b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀ ∂even m

lemma offs_nn (σ : ℕ → H → U) (N h₀ i) : 0 ≤ offs hm K Q α b nx σ N h₀ i := integral_nonneg fun _ => toll_nn (fun _ _ => off_nonneg _ _ _) _ _

/-- Over the circles they are at most twice what is lacked. -/
lemma offs_sum (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (σ : ℕ → H → U) (N h₀) : ∑ i, offs hm K Q α b nx σ N h₀ i ≤ 2 * lacked hm K Q α b nx σ N h₀ := by
  have c1 : ∀ i, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀ := fun i => toll_cont hm K σ (e := fun t n h => off (α (b h) (σ n h)) t i) (fun _ _ => off_cont _ i) _ h₀
  have c2 : Continuous fun t => toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) N h₀ := toll_cont hm K σ (e := fun t n h => lack α b (dir t) h (σ n h)) (fun _ _ => lack_cont _ _) _ h₀
  simp only [offs, lacked]
  rw [← integral_finsetSum _ fun i _ => fine (c1 i), ← integral_const_mul]
  refine integral_mono (fine (continuous_finsetSum _ fun i _ => c1 i)) (fine (continuous_const.mul c2)) fun t => ?_
  simp only
  rw [← toll_sum, ← toll_mul]
  exact toll_mono (fun n h => by rw [← off_sum]; exact lack_sq hα (dir_sq hm t) h _) _ _

/-- No act is off by more than 4. -/
lemma offs_le (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (σ : ℕ → H → U) (N h₀ i) : offs hm K Q α b nx σ N h₀ i ≤ 4 * N := by
  have c1 : Continuous fun t => toll (lifeAt hm K Q b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀ := toll_cont hm K σ (e := fun t n h => off (α (b h) (σ n h)) t i) (fun _ _ => off_cont _ i) _ h₀
  have h1 := integral_mono (μ := even m) (fine c1) (integrable_const (4 * (N : ℝ))) fun t => by
    have h2 : ∀ n h, toll (lifeAt hm K Q b nx t) σ (fun _ _ => (4 : ℝ)) n h = 4 * n := fun n => by
      induction n with
      | zero => intro h; simp [toll]
      | succ n ih => intro h; rw [toll]; simp only [ih, one_mean]; push_cast; ring
    refine (toll_mono (fun n h => ?_) N h₀).trans (h2 N h₀).le
    have h3 : off (α (b h) (σ n h)) t i ≤ (α (b h) (σ n h) - dir t) ⬝ᵥ (α (b h) (σ n h) - dir t) := by
      rw [off_sum]; exact single_le_sum (f := fun i => off (α (b h) (σ n h)) t i) (fun i _ => off_nonneg _ _ _) (mem_univ i)
    have h4 := lack_sq hα (dir_sq hm t) (b := b) h (σ n h)
    have h5 := (abs_le.1 (dot_le (hα (b h) (σ n h)) (dir_sq hm t).le)).1
    simp only [lack] at h4
    linarith
  simp only [integral_const, probReal_univ, one_smul] at h1
  exact h1

/-- **The floor on one circle.** `F j`: how much the keys of `j` acts can have swung there, squared and summed, whatever is done. A key is `c ≤ ℓ` times its part in the ball and a rest; only the rest swings for nothing. -/
theorem floor_circle (hc : ∀ g u, |c g u| ≤ ℓ) (i : Fin m) {F : ℕ → ℝ} (F0 : ∀ j, 0 ≤ F j) (σ : ℕ → H → U) (N : ℕ) (h₀ : H)
    (hF : ∀ t r j, r + 1 + j = N → toll (lifeAt hm K Q b nx t) σ (ere r fun n h => on (φ (b h) (σ n h) - c (b h) (σ n h) • α (b h) (σ n h)) i) N h₀ ≤ F j) :
    ∑ j ∈ range N, 3 / 32 * Y ^ 2 / (ℓ ^ 2 * offs hm K Q α b nx σ N h₀ i + 3 / 16 * m * Y ^ 2 + F j) ≤ offs hm K Q α b nx σ N h₀ i := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  set O := offs hm K Q α b nx σ N h₀ i with hO
  have O0 : 0 ≤ O := offs_nn hm K σ N h₀ i
  have c0 : Continuous fun t => toll (lifeAt hm K Q b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀ := toll_cont hm K σ (e := fun t n h => off (α (b h) (σ n h)) t i) (fun _ _ => off_cont _ i) _ h₀
  have c1 : ∀ r, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) N h₀ := fun r =>
    toll_cont hm K σ (e := fun t => only r fun n h => off (α (b h) (σ n h)) t i) (fun n h => by unfold only; split_ifs; exacts [off_cont _ i, continuous_const]) _ h₀
  have c2 : ∀ D r, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (ere r fun n h => tells φ α c b ℓ Y D t i h (σ n h)) N h₀ := fun D r =>
    toll_cont hm K σ (e := fun t => ere r fun n h => tells φ α c b ℓ Y D t i h (σ n h)) (fun n h => by unfold ere; split_ifs; exacts [continuous_const.mul ((continuous_const.mul (off_cont _ i)).add continuous_const), continuous_const]) _ h₀
  have one : ∀ j ∈ range N, 3 / 32 * Y ^ 2 / (ℓ ^ 2 * O + 3 / 16 * m * Y ^ 2 + F j) ≤ ∫ t, toll (lifeAt hm K Q b nx t) σ (only (N - 1 - j) fun n h => off (α (b h) (σ n h)) t i) N h₀ ∂even m := fun j hj => by
    have hjN := mem_range.1 hj
    set r := N - 1 - j with hr
    have eN : r + 1 + j = N := by omega
    have O1 : 0 ≤ ℓ ^ 2 * O := by positivity
    set q := ℓ ^ 2 * O + 3 / 16 * m * Y ^ 2 + F j with hq
    have q1 : 3 / 16 * m * Y ^ 2 ≤ q := by linarith [F0 j]
    have q0 : 0 < q := lt_of_lt_of_le (by positivity) q1
    set D := 3 * Y ^ 2 / (4 * q) with hD
    have D0 : 0 < D := by positivity
    have h1 := circle_two (α := α) (Q := Q) (b := b) (nx := nx) (D := D) hm K hc D0 (by rw [hD, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; linarith) σ r j h₀ i
    rw [eN] at h1
    have h2 : ∫ t, toll (lifeAt hm K Q b nx t) σ (ere r fun n h => tells φ α c b ℓ Y D t i h (σ n h)) N h₀ ∂even m ≤ ∫ t, D / (6 * Y ^ 2) * (ℓ ^ 2 * toll (lifeAt hm K Q b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀ + F j) ∂even m := by
      refine integral_mono (fine (c2 D r)) (fine (continuous_const.mul ((continuous_const.mul c0).add continuous_const))) fun t => ?_
      refine le_trans ?_ (mul_le_mul_of_nonneg_left (add_le_add le_rfl (hF t r j eN)) (by positivity : 0 ≤ D / (6 * Y ^ 2)))
      rw [← toll_mul, ← toll_add, ← toll_mul]
      refine toll_mono (fun n h => ?_) _ _
      have a1 := off_nonneg (α (b h) (σ n h)) t i
      unfold ere
      split_ifs
      · exact le_rfl
      · rw [add_zero]; positivity
    rw [integral_const_mul, integral_add (f := fun t => ℓ ^ 2 * toll (lifeAt hm K Q b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀) (fine (continuous_const.mul c0)) (integrable_const _), integral_const_mul] at h2
    simp only [integral_const, probReal_univ, one_smul] at h2
    change _ ≤ D / (6 * Y ^ 2) * (ℓ ^ 2 * O + F j) at h2
    have q2 : 0 ≤ 3 / 16 * m * Y ^ 2 := by positivity
    have h3 : D / (6 * Y ^ 2) * (ℓ ^ 2 * O + F j) ≤ D / (6 * Y ^ 2) * q := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have h4 := mul_le_mul_of_nonneg_left (h2.trans h3) D0.le
    have e : 3 / 32 * Y ^ 2 / q = D / 4 - D * (D / (6 * Y ^ 2) * q) := by rw [hD]; field_simp; ring
    rw [e]; linarith
  refine (sum_le_sum one).trans (le_of_eq ?_)
  rw [sum_range_reflect fun r => ∫ t, toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) N h₀ ∂even m, ← integral_finsetSum _ fun r _ => fine (c1 r)]
  simp only [toll_acts]; rfl
end Circle

/-! ### The body -/

/-- Forth and back. -/
def sg (j : ℕ) : ℝ := if j % 2 = 0 then 1 else -1

lemma sg_sq (j) : sg j * sg j = 1 := by unfold sg; split_ifs <;> norm_num

/-- What the body does whatever the aim, told ahead. It goes by strides, a turn forth and a turn back, and by rounds of two strides for one circle. -/
structure Road (m : ℕ) where
  /-- The circle of each round. -/
  r : ℕ → Fin m
  /-- How far the keys lean to it, in the first stride to its one side, in the second to its other. -/
  s : ℕ → ℝ
  /-- How much harder the turn forth pushes along the aim than the turn back. -/
  p : ℕ → ℝ
  /-- Whether an aim binds for the whole stride. -/
  tied : ℕ → Bool
  push : ∀ q, |p q| ≤ 1
  ok : ∀ q, tied q = false → p q = 0

section Body
variable {m : ℕ} (R : Road m) {S Y : ℝ}

/-- The side the stride of turn `j` leans to. -/
def Road.side (j : ℕ) : Fin m × Bool := (R.r (j / 4), decide (j / 2 % 2 = 0))

/-- An act stays, or turns on with an aim. The place: the turns made, and the aim of the stride. No chance. -/
def road (m : ℕ) : Map (ℕ × Ball (Fin m × Bool)) (Bool × Ball (Fin m × Bool)) Unit where
  c _ _ _ := 1
  go g u _ := if u.1 then (g.1 + 1, if g.1 % 2 = 0 then u.2 else g.2) else g
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- The aim in force. -/
def Road.aim (g : ℕ × Ball (Fin m × Bool)) (u : Bool × Ball (Fin m × Bool)) : Ball (Fin m × Bool) := if g.1 % 2 = 1 ∧ R.tied (g.1 / 4) then g.2 else u.2

/-- The part in the ball: the aim, for a turn. -/
def Road.part (g : ℕ × Ball (Fin m × Bool)) (u : Bool × Ball (Fin m × Bool)) : Fin m × Bool → ℝ := if u.1 then (R.aim g u).1 else 0

/-- The keys: `1 + p` times the aim and the lean, then `1 - p` times the aim less the lean. To stay pays nothing. -/
def Road.key (g : ℕ × Ball (Fin m × Bool)) (u : Bool × Ball (Fin m × Bool)) : Fin m × Bool → ℝ :=
  if u.1 then (1 + sg g.1 * R.p (g.1 / 4)) • (R.aim g u).1 + (sg g.1 * R.s (g.1 / 4)) • Pi.single (R.side g.1) 1 else 0

def Road.held (g : ℕ × Ball (Fin m × Bool)) : Fin m × Bool → ℝ := if g.1 % 2 = 0 then 0 else -(R.p (g.1 / 4) • g.2.1 + R.s (g.1 / 4) • Pi.single (R.side g.1) 1)

lemma Road.key_dot (g) (a : Ball (Fin m × Bool)) (w : Fin m × Bool → ℝ) : R.key g (true, a) ⬝ᵥ w = (1 + sg g.1 * R.p (g.1 / 4)) * ((R.aim g (true, a)).1 ⬝ᵥ w) + sg g.1 * R.s (g.1 / 4) * w (R.side g.1) := by
  simp only [Road.key, ite_true, add_dotProduct, smul_dotProduct, single_one_dotProduct, smul_eq_mul]

lemma Road.swing (hs : ∀ q, |R.s q| ≤ S) : Swing (road m) R.key R.part R.held (1 + S) where
  ball g u := by unfold Road.part; split_ifs; exacts [(R.aim g u).2, by simp]
  key g u w := by
    obtain ⟨j, a₀⟩ := g
    rcases u with ⟨_ | _, a⟩
    · simp [Road.key, Road.part, road]
    · rw [Road.key_dot]
      simp only [Road.part, road, ite_true, univ_unique, sum_singleton, one_mul]
      rcases Nat.mod_two_eq_zero_or_one j with h | h
      · simp [Road.held, Road.aim, Road.side, sg, h, show (j + 1) % 2 = 1 by omega, show (j + 1) / 2 = j / 2 by omega, show (j + 1) / 4 = j / 4 by omega, add_dotProduct]; ring
      · by_cases ht : R.tied (j / 4) = true
        · simp [Road.held, Road.aim, sg, h, ht, show (j + 1) % 2 = 0 by omega, add_dotProduct]; ring
        · simp [Road.held, Road.aim, sg, h, ht, R.ok _ (Bool.eq_false_iff.2 ht), show (j + 1) % 2 = 0 by omega]
  near g w hw := by
    have hS := (abs_nonneg _).trans (hs 0)
    unfold Road.held; split_ifs
    · rw [zero_dotProduct, abs_zero]; linarith
    · have h1 := mul_le_mul (hs (g.1 / 4)) (one_le hw (R.side g.1)) (abs_nonneg _) hS
      have h2 := mul_le_mul (R.push (g.1 / 4)) (dot_le g.2.2 hw) (abs_nonneg _) zero_le_one
      rw [neg_dotProduct, abs_neg, add_dotProduct, smul_dotProduct, smul_dotProduct, single_one_dotProduct, smul_eq_mul, smul_eq_mul]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]; linarith

lemma Road.coef (j : ℕ) : |1 + sg j * R.p (j / 4)| ≤ 2 := by
  have h := abs_le.1 (R.push (j / 4))
  unfold sg; split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩

lemma Road.small (hs : ∀ q, |R.s q| ≤ S) (hY : 2 * (2 + S) ≤ Y) : Small R.key Y where
  pos := by linarith [(abs_nonneg _).trans (hs 0)]
  half g u v hv := by
    have hS := (abs_nonneg _).trans (hs 0)
    rcases u with ⟨_ | _, a⟩
    · simp [Road.key]; linarith
    · rw [Road.key_dot]
      have a1 := mul_le_mul (R.coef g.1) (dot_le (R.aim g (true, a)).2 hv) (abs_nonneg _) zero_le_two
      have h1 : |sg g.1| = 1 := by unfold sg; split_ifs <;> simp
      have a3 := mul_le_mul (hs (g.1 / 4)) (one_le hv (R.side g.1)) (abs_nonneg _) hS
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul, abs_mul, h1, one_mul]; linarith

/-- What a turn from place `j` swings on circle `i` across its aim, squared. -/
def Road.rock (i : Fin m) (j : ℕ) : ℝ := if R.r (j / 4) = i then R.s (j / 4) ^ 2 else 0

lemma Road.rock_nn (i j) : 0 ≤ R.rock i j := by unfold Road.rock; split_ifs <;> positivity

lemma Road.rock_on (i : Fin m) (g) (u : Bool × Ball (Fin m × Bool)) : on (R.key g u - (1 + sg g.1 * R.p (g.1 / 4)) • R.part g u) i = if u.1 then R.rock i g.1 else 0 := by
  rcases u with ⟨_ | _, a⟩
  · simp [Road.key, Road.part, on]
  · have e := sg_sq g.1
    simp only [Road.key, Road.part, ite_true, add_sub_cancel_left, on, Pi.smul_apply, smul_eq_mul, Pi.single_apply, Road.side, Road.rock, Prod.mk.injEq]
    by_cases h : R.r (g.1 / 4) = i
    · subst h
      by_cases h2 : g.1 / 2 % 2 = 0 <;> simp [h2] <;> linear_combination R.s (g.1 / 4) ^ 2 * e
    · have h' : ¬ i = R.r (g.1 / 4) := fun e => h e.symm
      simp [h, h']

/-- Whatever is done, `n` acts swing no more than the next `n` places have. -/
lemma Road.rock_most {H : Type*} (K : Small R.key Y) {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v ≤ 1) {b : H → ℕ × Ball (Fin m × Bool)} {nx : H → Bool × Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (road m).go (b h) u o.1) (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (i : Fin m) (l : ℕ) :
    ∀ n h, toll (life (road m) K hv b nx) σ (ere l fun n h => on (R.key (b h) (σ n h) - (1 + sg (b h).1 * R.p ((b h).1 / 4)) • R.part (b h) (σ n h)) i) n h ≤ ∑ x ∈ range (n - (l + 1)), R.rock i ((b h).1 + x)
  | 0, h => by simp [toll]
  | n + 1, h => by
    set L := life (road m) K hv b nx
    have ih := fun o => Road.rock_most K hv hb σ i l n (nx h (σ n h) o)
    have h1 : ∑ o, L.p h (σ n h) o * toll L σ (ere l fun n h => on (R.key (b h) (σ n h) - (1 + sg (b h).1 * R.p ((b h).1 / 4)) • R.part (b h) (σ n h)) i) n (nx h (σ n h) o) ≤ ∑ x ∈ range (n - (l + 1)), R.rock i ((if (σ n h).1 then (b h).1 + 1 else (b h).1) + x) := by
      refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih o) (L.nn _ _ _)).trans (le_of_eq ?_)
      have e : ∀ o, (b (nx h (σ n h) o)).1 = if (σ n h).1 then (b h).1 + 1 else (b h).1 := fun o => by rw [hb]; simp only [road]; split_ifs <;> rfl
      simp only [e]; rw [← sum_mul, L.one, one_mul]
    rw [toll]
    refine (add_le_add le_rfl h1).trans ?_
    unfold ere
    split_ifs with h2 h3 h3
    · beta_reduce
      rw [Road.rock_on, ite_eq_left h3, show n + 1 - (l + 1) = n - (l + 1) + 1 by omega, sum_range_succ', add_zero, add_comm]
      refine add_le_add (le_of_eq (sum_congr rfl fun x _ => by congr 1; ring)) le_rfl
    · beta_reduce
      rw [Road.rock_on, ite_eq_right h3, zero_add]
      exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (by omega)) fun _ _ _ => R.rock_nn _ _
    · rw [show n - (l + 1) = 0 by omega]; simp; exact sum_nonneg fun _ _ => R.rock_nn _ _
    · rw [show n - (l + 1) = 0 by omega]; simp; exact sum_nonneg fun _ _ => R.rock_nn _ _

/-- What living has shown of circle `i` in `q` rounds. -/
def Road.seen (i : Fin m) (q : ℕ) : ℝ := ∑ x ∈ range q, if R.r x = i then R.s x ^ 2 else 0

lemma Road.seen_nn (i q) : 0 ≤ R.seen i q := sum_nonneg fun _ _ => by split_ifs <;> positivity

lemma Road.rock_seen (hs : ∀ q, |R.s q| ≤ S) (i : Fin m) (J : ℕ) : ∑ x ∈ range J, R.rock i x ≤ 4 * R.seen i (J / 4) + 3 * S ^ 2 := by
  have h1 : ∀ q, ∑ x ∈ range (4 * q), R.rock i x = 4 * R.seen i q := fun q => by
    induction q with
    | zero => simp [Road.seen]
    | succ q ih =>
      rw [show 4 * (q + 1) = 4 * q + 1 + 1 + 1 + 1 by ring, sum_range_succ, sum_range_succ, sum_range_succ, sum_range_succ, ih, Road.seen, Road.seen, sum_range_succ]
      simp only [Road.rock, show (4 * q + 1 + 1 + 1) / 4 = q by omega, show (4 * q + 1 + 1) / 4 = q by omega, show (4 * q + 1) / 4 = q by omega, show 4 * q / 4 = q by omega]
      ring
  have h2 : ∀ x, R.rock i x ≤ S ^ 2 := fun x => by
    unfold Road.rock; split_ifs
    · exact sq_le_sq' (abs_le.1 (hs _)).1 (abs_le.1 (hs _)).2
    · positivity
  calc _ ≤ ∑ x ∈ range (4 * (J / 4) + 1 + 1 + 1), R.rock i x := sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (by omega)) fun _ _ _ => R.rock_nn _ _
    _ ≤ _ := by rw [sum_range_succ, sum_range_succ, sum_range_succ, h1]; linarith [h2 (4 * (J / 4)), h2 (4 * (J / 4) + 1), h2 (4 * (J / 4) + 1 + 1)]
end Body

/-! ### The agent -/

section Agent
variable {m : ℕ} (R : Road m) (ask : ℕ → Option (Fin m)) (Y : ℝ)

/-- What turn `j` asks. A round that asks for a circle spends one stride on each of its sides. -/
def asks (j : ℕ) : Option (Fin m × Bool) := (ask (j / 4)).map fun i => (i, decide (j / 2 % 2 = 0))

/-- The weight a pay gets in the sum for `x`: 1 if `x` is asked, and the lean, if it is to `x`, weighed such that over a stride the aim falls out. -/
def Road.wt (j : ℕ) (x : Fin m × Bool) : ℝ := (if asks ask j = some x then 1 else 0) + R.s (j / 4) * (sg j - R.p (j / 4)) * (if R.side j = x then 1 else 0)

/-- What a stride shows of `x`: its two pays, weighed, come to this times `v x` in the mean. -/
def Road.gain (c : ℕ) (x : Fin m × Bool) : ℝ := 2 * (if asks ask (2 * c) = some x then 1 else 0) + 2 * R.s (c / 2) ^ 2 * (if R.side (2 * c) = x then 1 else 0)

/-- What `c` strides have shown. -/
def Road.cov (c : ℕ) (x : Fin m × Bool) : ℝ := ∑ c' ∈ range c, R.gain ask c' x

/-- What `q` rounds have shown of either side of circle `i`: by asking, and by living. -/
def Road.met (q : ℕ) (i : Fin m) : ℝ := 2 * (∑ x ∈ range q, if ask x = some i then 1 else 0) + 2 * R.seen i q

/-- The aim of a new stride: the side it asks, or where the sums point; a circle too little is known of counts as 0. -/
noncomputable def Road.aims (j : ℕ) (T : Fin m × Bool → ℝ) : Ball (Fin m × Bool) := match asks ask j with
  | some x => ⟨Pi.single x 1, by simp⟩
  | none => unit fun x => if 6 * m * Y ^ 2 ≤ R.met ask (j / 4) x.1 then T x / R.cov ask (j / 2) x else 0

/-- The aim now: held through a stride. The record: the place, and a sum for each number. -/
noncomputable def Road.now (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) : Ball (Fin m × Bool) := if h.1.1 % 2 = 0 then R.aims ask Y h.1.1 h.2 else h.1.2

/-- Turns always. -/
noncomputable def Road.agent (_ : ℕ) (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) : Bool × Ball (Fin m × Bool) := (true, R.now ask Y h)

noncomputable def Road.jot (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) (u : Bool × Ball (Fin m × Bool)) (o : Unit × Bool) : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ) :=
  ((road m).go h.1 u o.1, h.2 + (if o.2 then Y else -Y) • R.wt ask h.1.1)

/-- How far a sum is off. -/
noncomputable def Road.err (v : Fin m × Bool → ℝ) (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) (x : Fin m × Bool) : ℝ :=
  h.2 x - R.cov ask (h.1.1 / 2) x * v x - if h.1.1 % 2 = 0 then 0 else R.wt ask (h.1.1 - 1) x * ((1 + R.p (h.1.1 / 4)) * (h.1.2.1 ⬝ᵥ v) + R.s (h.1.1 / 4) * v (R.side h.1.1))

variable {R ask Y}

lemma asks_side {j j' : ℕ} (h : j / 2 = j' / 2) : asks ask j = asks ask j' := by simp only [asks, h, show j / 4 = j' / 4 by omega]
lemma side_side {j j' : ℕ} (h : j / 2 = j' / 2) : R.side j = R.side j' := by simp only [Road.side, h, show j / 4 = j' / 4 by omega]

lemma ind_sq (P : Prop) [Decidable P] : (if P then (1 : ℝ) else 0) * (if P then 1 else 0) = if P then 1 else 0 := by split_ifs <;> norm_num
lemma ind_nn (P : Prop) [Decidable P] : (0 : ℝ) ≤ if P then 1 else 0 := by split_ifs <;> norm_num
lemma ind_le (P : Prop) [Decidable P] : (if P then (1 : ℝ) else 0) ≤ 1 := by split_ifs <;> norm_num

lemma gain_nn (c x) : 0 ≤ R.gain ask c x := add_nonneg (mul_nonneg two_pos.le (ind_nn _)) (mul_nonneg (by positivity) (ind_nn _))

lemma cov_le {c c' : ℕ} (h : c ≤ c') (x) : R.cov ask c x ≤ R.cov ask c' x := sum_le_sum_of_subset_of_nonneg (range_subset_range.2 h) fun _ _ _ => gain_nn _ _

/-- Both strides of a round together show both sides of its circles alike. -/
lemma cov_met (q : ℕ) (x : Fin m × Bool) : R.cov ask (2 * q) x = R.met ask q x.1 := by
  obtain ⟨i, b⟩ := x
  induction q with
  | zero => simp [Road.cov, Road.met, Road.seen]
  | succ q ih =>
    have e : R.met ask (q + 1) i = R.met ask q i + 2 * (if ask q = some i then 1 else 0) + 2 * (if R.r q = i then R.s q ^ 2 else 0) := by
      simp only [Road.met, Road.seen, sum_range_succ]; ring
    rw [show 2 * (q + 1) = 2 * q + 1 + 1 by ring, Road.cov, sum_range_succ, sum_range_succ, ← Road.cov, ih, e]
    simp only [Road.gain, asks, Road.side, show 2 * (2 * q) / 4 = q by omega, show 2 * q / 2 = q by omega, show 2 * (2 * q + 1) / 4 = q by omega, show (2 * q + 1) / 2 = q by omega,
      show 2 * (2 * q) / 2 % 2 = 0 by omega, show 2 * (2 * q + 1) / 2 % 2 = 1 by omega]
    rcases h : ask q with _ | i' <;> by_cases h2 : R.r q = i <;> cases b <;> simp [h2] <;> ring

lemma met_nn (q i) : 0 ≤ R.met ask q i := add_nonneg (mul_nonneg two_pos.le (sum_nonneg fun _ _ => ind_nn _)) (mul_nonneg two_pos.le (R.seen_nn _ _))

lemma met_cov (c : ℕ) (x : Fin m × Bool) : R.met ask (c / 2) x.1 ≤ R.cov ask c x := by rw [← cov_met]; exact cov_le (Nat.mul_div_le _ _) x

/-- The noise a stride brings. -/
lemma wt_sq {j : ℕ} (h : j % 2 = 0) (x) : R.wt ask j x ^ 2 + R.wt ask (j + 1) x ^ 2 ≤ 3 * R.gain ask (j / 2) x := by
  simp only [Road.wt, Road.gain, asks_side (ask := ask) (show (j + 1) / 2 = j / 2 by omega), side_side (R := R) (show (j + 1) / 2 = j / 2 by omega), sg, h, show (j + 1) % 2 = 1 by omega, show (j + 1) / 4 = j / 4 by omega, show 2 * (j / 2) = j by omega, show j / 2 / 2 = j / 4 by omega, ite_true, one_ne_zero, ite_false]
  have p := abs_le.1 (R.push (j / 4))
  set A : ℝ := if asks ask j = some x then 1 else 0 with hA
  set I : ℝ := if R.side j = x then 1 else 0 with hI
  have a1 : A * A = A := ind_sq _
  have a2 : I * I = I := ind_sq _
  have a3 : 0 ≤ A := ind_nn _
  have a4 : 0 ≤ I := ind_nn _
  set s := R.s (j / 4)
  set q := R.p (j / 4)
  have q2 : q ^ 2 ≤ 1 := by nlinarith
  have h1 : (2 * A + q * s * I) ^ 2 ≥ 0 := sq_nonneg _
  have h3 := mul_nonneg (mul_nonneg (sq_nonneg s) a4) (sub_nonneg.2 q2)
  have e : (A + s * (1 - q) * I) ^ 2 + (A + s * (-1 - q) * I) ^ 2 = 2 * (A * A) - 4 * q * s * I * A + 2 * s ^ 2 * (1 + q ^ 2) * (I * I) := by ring
  have e1 : (2 * A + q * s * I) ^ 2 = 4 * (A * A) + 4 * q * s * I * A + q ^ 2 * s ^ 2 * (I * I) := by ring
  rw [e, a1, a2]; rw [e1, a1, a2] at h1
  nlinarith

/-- What stands at any place in a life of the agent: the aim held is the one the stride asks. -/
def Fit (ask : ℕ → Option (Fin m)) (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) : Prop := h.1.1 % 2 = 1 → ∀ x, asks ask h.1.1 = some x → h.1.2.1 = Pi.single x 1

lemma aim_now (h) : R.aim h.1 (true, R.now ask Y h) = R.now ask Y h := by
  unfold Road.aim Road.now
  rcases Nat.mod_two_eq_zero_or_one h.1.1 with e | e <;> simp [e]

lemma go_fit (h) (o) : Fit ask (R.jot ask Y h (R.agent ask Y 0 h) o) := by
  obtain ⟨⟨j, a⟩, T⟩ := h
  intro h1 x h2
  simp only [Road.jot, road, Road.agent, ite_true] at h1 h2 ⊢
  have e : j % 2 = 0 := by omega
  rw [asks_side (j' := j) (by omega)] at h2
  simp only [e, ite_true, Road.now, Road.aims]
  rw [h2]

/-- The errors only take in the noise of the pays. -/
lemma err_step (v : Fin m × Bool → ℝ) {h} (hf : Fit ask h) (o) (x) : R.err ask v (R.jot ask Y h (R.agent ask Y 0 h) o) x = R.err ask v h x + R.wt ask h.1.1 x * ((if o.2 then Y else -Y) - R.key h.1 (R.agent ask Y 0 h) ⬝ᵥ v) := by
  rw [Road.agent, R.key_dot, aim_now]
  obtain ⟨⟨j, a⟩, T⟩ := h
  generalize hy : (if o.2 then Y else -Y) = y
  rcases Nat.mod_two_eq_zero_or_one j with e | e
  · simp only [Road.err, Road.jot, road, ite_true, hy, e, show (j + 1) % 2 = 1 by omega, one_ne_zero, ite_false, show (j + 1) / 2 = j / 2 by omega, show (j + 1) / 4 = j / 4 by omega, Nat.add_sub_cancel, Pi.add_apply, Pi.smul_apply, smul_eq_mul, sg, Road.side]
    ring
  · have en : R.now ask Y ((j, a), T) = a := by simp [Road.now, e]
    have e1 : R.wt ask (j - 1) x = (if asks ask j = some x then 1 else 0) + R.s (j / 4) * (1 - R.p (j / 4)) * (if R.side j = x then 1 else 0) := by
      simp only [Road.wt, asks_side (ask := ask) (show (j - 1) / 2 = j / 2 by omega), side_side (R := R) (show (j - 1) / 2 = j / 2 by omega), sg, show (j - 1) / 4 = j / 4 by omega, show (j - 1) % 2 = 0 by omega, ite_true]
    have e2 : R.wt ask j x = (if asks ask j = some x then 1 else 0) + R.s (j / 4) * (-1 - R.p (j / 4)) * (if R.side j = x then 1 else 0) := by simp [Road.wt, sg, e]
    have e3 : R.gain ask (j / 2) x = 2 * (if asks ask j = some x then 1 else 0) + 2 * R.s (j / 4) ^ 2 * (if R.side j = x then 1 else 0) := by
      simp only [Road.gain, asks_side (ask := ask) (show 2 * (j / 2) / 2 = j / 2 by omega), side_side (R := R) (show 2 * (j / 2) / 2 = j / 2 by omega), show j / 2 / 2 = j / 4 by omega]
    have e4 : R.cov ask ((j + 1) / 2) x = R.cov ask (j / 2) x + R.gain ask (j / 2) x := by rw [show (j + 1) / 2 = j / 2 + 1 by omega, Road.cov, sum_range_succ, ← Road.cov]
    have a1 : (if asks ask j = some x then (1 : ℝ) else 0) * (a.1 ⬝ᵥ v) = (if asks ask j = some x then 1 else 0) * v x := by
      split_ifs with h
      · rw [show a.1 = Pi.single x 1 from hf e x h, single_one_dotProduct]
      · simp
    have a2 : (if R.side j = x then (1 : ℝ) else 0) * v (R.side j) = (if R.side j = x then 1 else 0) * v x := by split_ifs with h <;> simp [h]
    simp only [en, Road.err, Road.jot, road, ite_true, hy, e, show (j + 1) % 2 = 0 by omega, one_ne_zero, ite_false, e4, e1, e2, e3, Pi.add_apply, Pi.smul_apply, smul_eq_mul, sg]
    linear_combination (2 : ℝ) * a1 + 2 * R.s (j / 4) ^ 2 * a2
end Agent

/-! ### What one act of it loses -/

section Most
variable {m : ℕ} {R : Road m} {ask : ℕ → Option (Fin m)} {S Y : ℝ}

/-- The noise still to come till `C` strides are made. -/
noncomputable def Road.bud (R : Road m) (ask : ℕ → Option (Fin m)) (C j : ℕ) (x : Fin m × Bool) : ℝ :=
  if j % 2 = 0 then 3 * (R.cov ask C x - R.cov ask (j / 2) x) else 3 * (R.cov ask C x - R.cov ask (j / 2 + 1) x) + R.wt ask j x ^ 2

lemma bud_step (C j : ℕ) (x) : R.bud ask C (j + 1) x + R.wt ask j x ^ 2 ≤ R.bud ask C j x := by
  rcases Nat.mod_two_eq_zero_or_one j with e | e
  · have h := wt_sq (R := R) (ask := ask) e x
    have h2 : R.cov ask (j / 2 + 1) x = R.cov ask (j / 2) x + R.gain ask (j / 2) x := by rw [Road.cov, sum_range_succ, ← Road.cov]
    simp only [Road.bud, e, show (j + 1) % 2 = 1 by omega, show (j + 1) / 2 = j / 2 by omega, ite_true, one_ne_zero, ite_false, h2]; linarith
  · simp only [Road.bud, e, show (j + 1) % 2 = 0 by omega, show (j + 1) / 2 = j / 2 + 1 by omega, ite_true, one_ne_zero, ite_false]; exact le_rfl

/-- What number `x` will cost stride `C`: with enough shown, the error of its sum, now and with the noise to come. -/
noncomputable def Road.owes (R : Road m) (ask : ℕ → Option (Fin m)) (Y : ℝ) (v : Fin m × Bool → ℝ) (C : ℕ) (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) (x : Fin m × Bool) : ℝ :=
  if 6 * m * Y ^ 2 ≤ R.met ask (C / 2) x.1 then 2 / R.cov ask C x ^ 2 * (R.err ask v h x ^ 2 + Y ^ 2 * R.bud ask C h.1.1 x) else 2 * v x ^ 2

variable (hm : 0 < m) (hY0 : 0 < Y) {v : Fin m × Bool → ℝ}

include hm hY0 in
/-- The stride that lives loses no more than is owed. -/
lemma aim_owes (hv : v ⬝ᵥ v = 1) {C : ℕ} (hC : ask (C / 2) = none) {h} (hj : h.1.1 = 2 * C) : 1 - (R.now ask Y h).1 ⬝ᵥ v ≤ ∑ x, R.owes ask Y v C h x := by
  obtain ⟨⟨j, a⟩, T⟩ := h
  simp only at hj; subst hj
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have e : R.now ask Y ((2 * C, a), T) = unit fun x => if 6 * m * Y ^ 2 ≤ R.met ask (C / 2) x.1 then T x / R.cov ask C x else 0 := by
    simp only [Road.now, Nat.mul_mod_right, ite_true, Road.aims, asks, show 2 * C / 4 = C / 2 by omega, hC, Option.map_none, show 2 * C / 2 = C by omega]
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  rw [e]
  refine (unit_near one_pos hv _).trans ?_
  rw [one_smul, one_pow, div_one, dotProduct, mul_sum]
  refine sum_le_sum fun x _ => ?_
  simp only [Pi.sub_apply, Road.owes, Road.bud, Road.err, Nat.mul_mod_right, ite_true, show 2 * C / 2 = C by omega]
  split_ifs with h1
  · have c0 : 0 < R.cov ask C x := lt_of_lt_of_le (by positivity) (h1.trans (met_cov C x))
    refine le_of_eq ?_
    field_simp; ring
  · refine le_of_eq ?_; ring

lemma owes_nn (C : ℕ) (h) (hj : h.1.1 ≤ 2 * C) (x) : 0 ≤ R.owes ask Y v C h x := by
  unfold Road.owes
  have b : 0 ≤ R.bud ask C h.1.1 x := by
    unfold Road.bud
    split_ifs with e
    · linarith [cov_le (R := R) (ask := ask) (show h.1.1 / 2 ≤ C by omega) x]
    · linarith [cov_le (R := R) (ask := ask) (show h.1.1 / 2 + 1 ≤ C by omega) x, sq_nonneg (R.wt ask h.1.1 x)]
  split_ifs <;> positivity

include hm hY0 in
/-- One act: `J` turns made, and the round isn't one that asks. In every world of the prior. -/
lemma live_one (K : Small R.key Y) (hv : v ⬝ᵥ v = 1) (hv2 : ∀ i, v (i, true) ^ 2 + v (i, false) ^ 2 = 1 / m) (a : Ball (Fin m × Bool)) (r J : ℕ) (hJ : ask (J / 4) = none) :
    toll (life (road m) K hv.le Prod.fst (R.jot ask Y)) (R.agent ask Y) (only r fun n h => lack R.part Prod.fst v h (R.agent ask Y n h)) (r + J + 1) ((0, a), 0) ≤
      ∑ i, 14 * Y ^ 2 / (m * Y ^ 2 + R.met ask (J / 4) i) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  set L := life (road m) K hv.le Prod.fst (R.jot ask Y) with hL
  set C := J / 2 with hC
  have hC4 : C / 2 = J / 4 := by omega
  have hC' : ask (C / 2) = none := by rw [hC4]; exact hJ
  have el : ∀ n h, lack R.part Prod.fst v h (R.agent ask Y n h) = 1 - (R.now ask Y h).1 ⬝ᵥ v := fun n h => by
    simp only [lack, Road.part, Road.agent, ite_true, aim_now]
  have two : ∀ n (h : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ)) (F : Unit × Bool → ℝ), ∑ o, L.p h (R.agent ask Y n h) o * F o =
      (1 + R.key h.1 (R.agent ask Y 0 h) ⬝ᵥ v / Y) / 2 * F ((), true) + (1 - R.key h.1 (R.agent ask Y 0 h) ⬝ᵥ v / Y) / 2 * F ((), false) := fun n h F => by
    refine (mean_two K hv.le h (R.agent ask Y n h) F).trans ?_
    simp [road, Road.agent]
  let Φ : (ℕ × Ball (Fin m × Bool)) × (Fin m × Bool → ℝ) → ℝ := fun h => if h.1.1 < 2 * C then ∑ x, R.owes ask Y v C h x else 1 - (R.now ask Y h).1 ⬝ᵥ v
  have top : ∀ h, h.1.1 ≤ 2 * C → Φ h ≤ ∑ x, R.owes ask Y v C h x := fun h hj => by
    simp only [Φ]; split_ifs with h1
    · exact le_rfl
    · exact aim_owes hm hY0 hv hC' (by omega)
  have start := toll_met (L := L) (σ := R.agent ask Y) (e := fun n h => lack R.part Prod.fst v h (R.agent ask Y n h)) (r := r) Φ (fun n h => h.1.1 + n = J + r ∧ Fit ask h)
    (fun h hP => by rw [el]; simp only [Φ]; rw [ite_eq_right (by omega)])
    (fun n h hn ⟨hP, hf⟩ => by
      refine ⟨fun o _ => ⟨?_, go_fit h o⟩, ?_⟩
      · change h.1.1 + 1 + (n - 1) = J + r; omega
      · rw [two]
        set q := R.key h.1 (R.agent ask Y 0 h) ⬝ᵥ v / Y with hq
        have q1 := abs_le.1 (K.one hv.le h.1 (R.agent ask Y 0 h))
        change (1 + q) / 2 * Φ (R.jot ask Y h (R.agent ask Y 0 h) ((), true)) + (1 - q) / 2 * Φ (R.jot ask Y h (R.agent ask Y 0 h) ((), false)) ≤ _
        by_cases h1 : h.1.1 < 2 * C
        · have g : ∀ y, Φ (R.jot ask Y h (R.agent ask Y 0 h) ((), y)) ≤ ∑ x, R.owes ask Y v C (R.jot ask Y h (R.agent ask Y 0 h) ((), y)) x := fun y => top _ (by change h.1.1 + 1 ≤ _; omega)
          refine (add_le_add (mul_le_mul_of_nonneg_left (g true) (by linarith [q1.1])) (mul_le_mul_of_nonneg_left (g false) (by linarith [q1.2]))).trans ?_
          rw [mul_sum, mul_sum, ← sum_add_distrib]
          simp only [Φ]; rw [ite_eq_left h1]
          refine sum_le_sum fun x _ => ?_
          unfold Road.owes
          split_ifs with h2
          · rw [err_step v hf, err_step v hf]
            change (1 + q) / 2 * (2 / R.cov ask C x ^ 2 * (_ + Y ^ 2 * R.bud ask C (h.1.1 + 1) x)) + (1 - q) / 2 * (2 / R.cov ask C x ^ 2 * (_ + Y ^ 2 * R.bud ask C (h.1.1 + 1) x)) ≤ _
            have b := mul_le_mul_of_nonneg_left (bud_step (R := R) (ask := ask) C h.1.1 x) (sq_nonneg Y)
            have hk : R.key h.1 (R.agent ask Y 0 h) ⬝ᵥ v = q * Y := by rw [hq]; field_simp
            rw [hk]
            simp only [ite_true, Bool.false_eq_true, ite_false]
            set E := R.err ask v h x
            set w := R.wt ask h.1.1 x
            set B := R.bud ask C (h.1.1 + 1) x
            have e4 : (1 + q) / 2 * (2 / R.cov ask C x ^ 2 * ((E + w * (Y - q * Y)) ^ 2 + Y ^ 2 * B)) + (1 - q) / 2 * (2 / R.cov ask C x ^ 2 * ((E + w * (-Y - q * Y)) ^ 2 + Y ^ 2 * B)) = 2 / R.cov ask C x ^ 2 * (E ^ 2 + Y ^ 2 * (B + w ^ 2) - (w * q * Y) ^ 2) := by ring
            rw [e4]
            exact mul_le_mul_of_nonneg_left (by linarith [sq_nonneg (w * q * Y)]) (by positivity)
          · exact le_of_eq (by ring)
        · have g : ∀ y, Φ (R.jot ask Y h (R.agent ask Y 0 h) ((), y)) = Φ h := fun y => by
            have a1 : h.1.1 % 2 = 0 := by omega
            have a2 : ¬ (R.jot ask Y h (R.agent ask Y 0 h) ((), y)).1.1 < 2 * C := by change ¬ h.1.1 + 1 < _; omega
            simp only [Φ]; rw [ite_eq_right h1, ite_eq_right a2]
            congr 3
            simp only [Road.jot, road, Road.agent, ite_true, a1]
            simp [Road.now, show (h.1.1 + 1) % 2 = 1 by omega]
          rw [g, g]; exact le_of_eq (by ring)) J ((0, a), 0) ⟨by simp only; omega, fun h => absurd h (by simp)⟩
  refine start.trans ((top _ (Nat.zero_le _)).trans ?_)
  rw [Fintype.sum_prod_type]
  refine sum_le_sum fun i _ => ?_
  rw [Fintype.sum_bool]
  have M0 := met_nn (R := R) (ask := ask) (J / 4) i
  simp only [Road.owes, hC4]
  split_ifs with h1
  · have one : ∀ b, 2 / R.cov ask C (i, b) ^ 2 * (R.err ask v ((0, a), 0) (i, b) ^ 2 + Y ^ 2 * R.bud ask C 0 (i, b)) ≤ 6 * Y ^ 2 / R.met ask (J / 4) i := fun b => by
      have c1 : R.met ask (J / 4) i ≤ R.cov ask C (i, b) := by have := met_cov (R := R) (ask := ask) C (i, b); rwa [hC4] at this
      have p0 : 0 < R.met ask (J / 4) i := lt_of_lt_of_le (by positivity) h1
      have c0 := lt_of_lt_of_le p0 c1
      have e : 2 / R.cov ask C (i, b) ^ 2 * (R.err ask v ((0, a), 0) (i, b) ^ 2 + Y ^ 2 * R.bud ask C 0 (i, b)) = 6 * Y ^ 2 / R.cov ask C (i, b) := by
        have : R.cov ask 0 (i, b) = 0 := by simp [Road.cov]
        simp only [Road.err, Road.bud, Nat.zero_mod, Nat.zero_div, ite_true, this, Pi.zero_apply]; field_simp; ring
      rw [e]
      exact div_le_div_of_nonneg_left (by positivity) p0 c1
    have p0 : 0 < R.met ask (J / 4) i := lt_of_lt_of_le (by positivity) h1
    refine (add_le_add (one true) (one false)).trans ?_
    rw [← add_div, div_le_div_iff₀ p0 (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left h1 (sq_nonneg Y)]
  · have e : 2 * v (i, true) ^ 2 + 2 * v (i, false) ^ 2 = 2 / m := by rw [← mul_add, hv2]; ring
    rw [e, div_le_div_iff₀ hm' (by positivity)]
    nlinarith [not_le.1 h1]
end Most

/-! ### How much to ask, and the two sides -/

section Plan
variable {m : ℕ} (R : Road m) (Y : ℝ) (N : ℕ)

/-- What circle `i` costs a life of `N` acts if `n` rounds ask for it: 8 a round, and what living loses with what those rounds and living itself have shown. -/
noncomputable def Road.cost (i : Fin m) (n : ℕ) : ℝ := 8 * n + ∑ J ∈ range N, 14 * Y ^ 2 / (m * Y ^ 2 + 2 * n + 2 * R.seen i (J / 4))

lemma Road.stops (i : Fin m) : ∃ n ∈ range (4 * N + 1), ∀ n' ∈ range (4 * N + 1), R.cost Y N i n ≤ R.cost Y N i n' := exists_min_image _ _ ⟨0, by simp⟩

/-- The rounds that ask for circle `i`: as many as make it cheapest. Known ahead. -/
noncomputable def Road.stop (i : Fin m) : ℕ := Classical.choose (R.stops Y N i)

lemma Road.stop_le (i : Fin m) {n : ℕ} (h : n ≤ 4 * N) : R.cost Y N i (R.stop Y N i) ≤ R.cost Y N i n := (Classical.choose_spec (R.stops Y N i)).2 n (mem_range.2 (by omega))

/-- All the rounds that ask, circle by circle; and then none. -/
noncomputable def Road.asked : List (Fin m) := (List.finRange m).flatMap fun i => List.replicate (R.stop Y N i) i
noncomputable def Road.plan (q : ℕ) : Option (Fin m) := (R.asked Y N)[q]?

lemma Road.asked_count (i : Fin m) : (R.asked Y N).count i = R.stop Y N i := by
  rw [Road.asked, List.count_flatMap, ← Fin.sum_univ_def]
  simp [List.count_replicate]

lemma Road.asked_length : (R.asked Y N).length = ∑ i, R.stop Y N i := by
  rw [Road.asked, List.length_flatMap, ← Fin.sum_univ_def]; simp

lemma count_get {α : Type*} [DecidableEq α] (l : List α) (i : α) (q : ℕ) : ∑ x ∈ range q, (if l[x]? = some i then (1 : ℝ) else 0) = (l.take q).count i := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [sum_range_succ, ih, List.take_add_one, List.count_append]
    rcases l[q]? with _ | y
    · simp
    · by_cases h : y = i <;> simp [h]

variable {R Y N} {S : ℝ}

lemma plan_met {q : ℕ} (h : (R.asked Y N).length ≤ q) (i : Fin m) : R.met (R.plan Y N) q i = 2 * R.stop Y N i + 2 * R.seen i q := by
  rw [Road.met]; unfold Road.plan
  rw [count_get, List.take_of_length_le h, Road.asked_count]

/-- **The agent**, in every world of the prior: no more than the cheapest plan, circle by circle. -/
theorem agent_most (hm : 0 < m) (hs : ∀ q, |R.s q| ≤ S) (hY : 2 * (2 + S) ≤ Y) (N : ℕ) (a : Ball (Fin m × Bool)) (t) :
    toll (lifeAt hm (R.small hs hY) (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (R.agent (R.plan Y N) Y) (fun n h => lack R.part Prod.fst (dir t) h (R.agent (R.plan Y N) Y n h)) N ((0, a), 0) ≤ ∑ i, R.cost Y N i (R.stop Y N i) := by
  have hY0 := (R.small hs hY).pos
  set l := (R.asked Y N).length with hl
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  let live : ℕ → ℝ := fun J => ∑ i, 14 * Y ^ 2 / (m * Y ^ 2 + 2 * R.stop Y N i + 2 * R.seen i (J / 4))
  have live0 : ∀ J, 0 ≤ live J := fun J => sum_nonneg fun i _ => by have := R.seen_nn i (J / 4); positivity
  have one : ∀ J ∈ range N, toll (lifeAt hm (R.small hs hY) (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (R.agent (R.plan Y N) Y) (only (N - 1 - J) fun n h => lack R.part Prod.fst (dir t) h (R.agent (R.plan Y N) Y n h)) N ((0, a), 0) ≤
      (if J < 4 * l then 2 else 0) + live J := fun J hJ => by
    have eN : N = N - 1 - J + J + 1 := by have := mem_range.1 hJ; omega
    split_ifs with h
    · refine le_trans ?_ (add_le_add le_rfl (live0 J))
      rw [add_zero]
      have two : ∀ h, lack R.part Prod.fst (dir t) h (R.agent (R.plan Y N) Y 0 h) ≤ 2 := fun h => by
        have := (abs_le.1 (dot_le ((R.swing hs).ball h.1 (R.agent (R.plan Y N) Y 0 h)) (dir_sq hm t).le)).1
        simp only [lack]; linarith
      have := toll_met (L := lifeAt hm (R.small hs hY) (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (σ := R.agent (R.plan Y N) Y) (e := fun n h => lack R.part Prod.fst (dir t) h (R.agent (R.plan Y N) Y n h)) (r := N - 1 - J)
        (fun _ => 2) (fun _ _ => True) (fun h _ => two h) (fun n h _ _ => ⟨fun _ _ => trivial, by rw [← sum_mul, (lifeAt hm (R.small hs hY) (road m) Prod.fst (R.jot (R.plan Y N) Y) t).one, one_mul]⟩) J ((0, a), 0) trivial
      rwa [← eN] at this
    · rw [zero_add]
      have hq : l ≤ J / 4 := by omega
      have := live_one hm hY0 (R.small hs hY) (dir_sq hm t) (fun i => dir_on hm t i) a (ask := R.plan Y N) (N - 1 - J) J (List.getElem?_eq_none hq)
      rw [← eN] at this
      refine this.trans (le_of_eq (sum_congr rfl fun i _ => ?_))
      rw [plan_met hq, ← add_assoc]
  rw [← toll_acts, ← sum_range_reflect]
  refine (sum_le_sum one).trans ?_
  rw [sum_add_distrib, sum_comm]
  simp only [Road.cost, sum_add_distrib]
  refine add_le_add ?_ le_rfl
  rw [← sum_filter, sum_const, nsmul_eq_mul, ← mul_sum, ← Nat.cast_sum, ← Road.asked_length, ← hl]
  have : #{J ∈ range N | J < 4 * l} ≤ 4 * l := (card_le_card fun J hJ => mem_range.2 (mem_filter.1 hJ).2).trans (card_range _).le
  have : (#{J ∈ range N | J < 4 * l} : ℝ) ≤ 4 * l := by exact_mod_cast this
  linarith

/-- **Any agent**, any record: no less than the cheapest plan over 614, in the mean over the prior. -/
theorem any_least (hm : 0 < m) (hs : ∀ q, |R.s q| ≤ S) (hY : 2 * (2 + S) ≤ Y) {H : Type*} {b : H → ℕ × Ball (Fin m × Bool)} {nx : H → Bool × Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (road m).go (b h) u o.1)
    (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (N : ℕ) (h₀ : H) (h0 : (b h₀).1 = 0) :
    ∑ i, R.cost Y N i (R.stop Y N i) ≤ 614 * lacked hm (R.small hs hY) (road m) R.part b nx σ N h₀ := by
  have hY0 := (R.small hs hY).pos
  have hS := (abs_nonneg _).trans (hs 0)
  have m1 : (1 : ℝ) ≤ m := Nat.one_le_cast.2 hm
  have hball := (R.swing hs).ball
  set O := fun i => offs hm (R.small hs hY) (road m) R.part b nx σ N h₀ i with hO
  have each : ∀ i, R.cost Y N i (R.stop Y N i) ≤ 307 * O i := fun i => by
    have O0 : 0 ≤ O i := offs_nn hm _ σ N h₀ i
    have fl := floor_circle (Q := road m) (b := b) (nx := nx) (c := fun g _ => 1 + sg g.1 * R.p (g.1 / 4)) (ℓ := 2) (F := fun J => ∑ x ∈ range J, R.rock i x) hm (R.small hs hY) (fun g _ => R.coef g.1) i (fun J => sum_nonneg fun _ _ => R.rock_nn _ _) σ N h₀
      (fun t r j e => by
        have := R.rock_most (R.small hs hY) (dir_sq hm t).le hb σ i r N h₀
        rw [h0, show N - (r + 1) = j by omega] at this
        simp only [zero_add] at this; exact this)
    have k1 : ⌊O i⌋₊ ≤ 4 * N := by
      have := offs_le (Q := road m) (b := b) (nx := nx) hm (R.small hs hY) hball σ N h₀ i
      exact Nat.floor_le_of_le (by push_cast; exact this)
    refine (R.stop_le Y N i k1).trans ?_
    have f1 := Nat.floor_le O0
    have f2 := (Nat.lt_floor_add_one (O i)).le
    set n : ℝ := (⌊O i⌋₊ : ℝ)
    have live : ∑ J ∈ range N, 14 * Y ^ 2 / (m * Y ^ 2 + 2 * n + 2 * R.seen i (J / 4)) ≤ 896 / 3 * O i := by
      refine le_trans ?_ (mul_le_mul_of_nonneg_left fl (by norm_num : (0 : ℝ) ≤ 896 / 3))
      rw [mul_sum]
      refine sum_le_sum fun J _ => ?_
      have r1 := R.rock_seen hs i J
      have r0 : 0 ≤ ∑ x ∈ range J, R.rock i x := sum_nonneg fun _ _ => R.rock_nn _ _
      have s0 := R.seen_nn i (J / 4)
      have y1 : (m : ℝ) * 16 ≤ m * Y ^ 2 := mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
      have y2 : 4 * S ^ 2 ≤ m * Y ^ 2 := by nlinarith [mul_le_mul_of_nonneg_right m1 (sq_nonneg Y)]
      have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
      have hO1 : offs hm (R.small hs hY) (road m) R.part b nx σ N h₀ i = O i := rfl
      rw [hO1]
      have p1 : 0 < 2 ^ 2 * O i + 3 / 16 * m * Y ^ 2 + ∑ x ∈ range J, R.rock i x := by positivity
      rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) p1]
      have : 2 ^ 2 * O i + 3 / 16 * m * Y ^ 2 + ∑ x ∈ range J, R.rock i x ≤ 2 * (m * Y ^ 2 + 2 * n + 2 * R.seen i (J / 4)) := by linarith
      nlinarith [mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ 14 * Y ^ 2)]
    simp only [Road.cost]; linarith
  have sm := offs_sum (Q := road m) (b := b) (nx := nx) hm (R.small hs hY) hball σ N h₀
  calc _ ≤ ∑ i, 307 * O i := sum_le_sum fun i _ => each i
    _ ≤ _ := by rw [← mul_sum]; linarith

/-- **One agent for every road.** Whatever the leans and the pushes, none included, and for every length of life: in each world of the prior it lacks at most 614 times what any agent lacks in the mean. -/
theorem one_agent (hm : 0 < m) (hs : ∀ q, |R.s q| ≤ S) (hY : 2 * (2 + S) ≤ Y) (a : Ball (Fin m × Bool)) (t) {H : Type*} {b : H → ℕ × Ball (Fin m × Bool)} {nx : H → Bool × Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (road m).go (b h) u o.1)
    (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (N : ℕ) (h₀ : H) (h0 : (b h₀).1 = 0) :
    toll (lifeAt hm (R.small hs hY) (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (R.agent (R.plan Y N) Y) (fun n h => lack R.part Prod.fst (dir t) h (R.agent (R.plan Y N) Y n h)) N ((0, a), 0) ≤
      614 * lacked hm (R.small hs hY) (road m) R.part b nx σ N h₀ := (agent_most hm hs hY N a t).trans (any_least hm hs hY hb σ N h₀ h0)

/-- The same in pay. `1 + S`: what a place can hold back. -/
theorem one_pay (hm : 0 < m) (hs : ∀ q, |R.s q| ≤ S) (hY : 2 * (2 + S) ≤ Y) (a : Ball (Fin m × Bool)) (t) {H : Type*} {b : H → ℕ × Ball (Fin m × Bool)} {nx : H → Bool × Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (road m).go (b h) u o.1)
    (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (N : ℕ) (h₀ : H) (h0 : (b h₀).1 = 0) :
    N - earn (lifeAt hm (R.small hs hY) (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (R.agent (R.plan Y N) Y) N ((0, a), 0) ≤
      614 * ∫ t, (N - earn (lifeAt hm (R.small hs hY) (road m) b nx t) σ N h₀) ∂even m + 615 * (1 + S) := by
  have z : ∀ g : ℕ × Ball (Fin m × Bool), g.1 = 0 → R.held g = 0 := fun g h => by simp [Road.held, h]
  have h1 := one_agent hm hs hY a t hb σ N h₀ h0
  have h2 := (abs_le.1 (comes_to (R.small hs hY) (dir_sq hm t).le (R.swing hs) (b := Prod.fst) (nx := R.jot (R.plan Y N) Y) (fun _ _ _ => rfl) (R.agent (R.plan Y N) Y) N ((0, a), 0))).1
  rw [z _ rfl, zero_dotProduct] at h2
  have c4 : Continuous fun t => toll (lifeAt hm (R.small hs hY) (road m) b nx t) σ (fun n h => lack R.part b (dir t) h (σ n h)) N h₀ := toll_cont hm _ σ (e := fun t n h => lack R.part b (dir t) h (σ n h)) (fun n h => lack_cont _ _) _ h₀
  have h3 := MeasureTheory.integral_mono (μ := even m) ((fine c4).sub (MeasureTheory.integrable_const (1 + S))) (fine ((continuous_const (y := (N : ℝ))).sub (earn_cont hm (R.small hs hY) σ N h₀))) fun t => by
    have a1 := (abs_le.1 (comes_to (R.small hs hY) (dir_sq hm t).le (R.swing hs) hb σ N h₀)).2
    rw [z _ h0, zero_dotProduct] at a1
    change toll (lifeAt hm (R.small hs hY) (road m) b nx t) σ (fun n h => lack R.part b (dir t) h (σ n h)) N h₀ - (1 + S) ≤ N - earn (lifeAt hm (R.small hs hY) (road m) b nx t) σ N h₀
    simp only [lifeAt]; linarith
  rw [MeasureTheory.integral_sub' (fine c4) (MeasureTheory.integrable_const _)] at h3
  simp only [MeasureTheory.integral_const, MeasureTheory.probReal_univ, one_smul] at h3
  change lacked hm (R.small hs hY) (road m) R.part b nx σ N h₀ - (1 + S) ≤ ∫ t, (N - earn (lifeAt hm (R.small hs hY) (road m) b nx t) σ N h₀) ∂even m at h3
  simp only [lifeAt] at h1 h2 h3 ⊢
  linarith
end Plan

/-! ### Two roads -/

/-- The wheel: an even lean to one side after the other, every turn with an aim of its own. `s = 0` is allowed. -/
def wheels (m : ℕ) (hm : 0 < m) (s : ℝ) : Road m where
  r q := ⟨q % m, Nat.mod_lt _ hm⟩
  s _ := s
  p _ := 0
  tied _ := false
  push _ := by simp
  ok _ _ := rfl

/-- The body that surges: `(1 + p) a`, then `(1 - p) a`, and no lean. -/
def surges (m : ℕ) (hm : 0 < m) {p : ℝ} (hp : |p| ≤ 1) : Road m where
  r _ := ⟨0, hm⟩
  s _ := 0
  p _ := p
  tied _ := true
  push _ := hp
  ok _ h := by simp at h

/-- **The wheel, for every lean `s ≥ 0` and every length of life.** -/
theorem wheel_one {m : ℕ} (hm : 0 < m) {s Y : ℝ} (hs : 0 ≤ s) (hY : 2 * (2 + s) ≤ Y) (a : Ball (Fin m × Bool)) (t) {H : Type*} {b : H → ℕ × Ball (Fin m × Bool)} {nx : H → Bool × Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (road m).go (b h) u o.1)
    (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (N : ℕ) (h₀ : H) (h0 : (b h₀).1 = 0) :
    let R := wheels m hm s
    have K : Small R.key Y := R.small (fun _ => (abs_of_nonneg hs).le) hY
    N - earn (lifeAt hm K (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (R.agent (R.plan Y N) Y) N ((0, a), 0) ≤ 614 * ∫ t, (N - earn (lifeAt hm K (road m) b nx t) σ N h₀) ∂even m + 615 * (1 + s) :=
  one_pay (R := wheels m hm s) hm (fun _ => (abs_of_nonneg hs).le) hY a t hb σ N h₀ h0

/-- **The body that surges**, where every direction swings and living shows nothing. The same agent. -/
theorem surge_one {m : ℕ} (hm : 0 < m) {p Y : ℝ} (hp : |p| ≤ 1) (hY : 4 ≤ Y) (a : Ball (Fin m × Bool)) (t) {H : Type*} {b : H → ℕ × Ball (Fin m × Bool)} {nx : H → Bool × Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (road m).go (b h) u o.1)
    (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (N : ℕ) (h₀ : H) (h0 : (b h₀).1 = 0) :
    let R := surges m hm hp
    have K : Small R.key Y := R.small (S := 0) (fun _ => abs_zero.le) (by linarith)
    N - earn (lifeAt hm K (road m) Prod.fst (R.jot (R.plan Y N) Y) t) (R.agent (R.plan Y N) Y) N ((0, a), 0) ≤ 614 * ∫ t, (N - earn (lifeAt hm K (road m) b nx t) σ N h₀) ∂even m + 615 := by
  have h := one_pay (R := surges m hm hp) (S := 0) hm (fun _ => abs_zero.le) (by linarith) a t hb σ N h₀ h0
  intro R K
  exact h.trans (le_of_eq (by ring))

end GaitAgent
end Bamdp

#print axioms Bamdp.GaitAgent.circle_two
#print axioms Bamdp.GaitAgent.floor_circle
#print axioms Bamdp.GaitAgent.Road.swing
#print axioms Bamdp.GaitAgent.Road.small
#print axioms Bamdp.GaitAgent.Road.rock_most
#print axioms Bamdp.GaitAgent.cov_met
#print axioms Bamdp.GaitAgent.wt_sq
#print axioms Bamdp.GaitAgent.err_step
#print axioms Bamdp.GaitAgent.aim_owes
#print axioms Bamdp.GaitAgent.live_one
#print axioms Bamdp.GaitAgent.agent_most
#print axioms Bamdp.GaitAgent.any_least
#print axioms Bamdp.GaitAgent.one_agent
#print axioms Bamdp.GaitAgent.one_pay
#print axioms Bamdp.GaitAgent.wheel_one
#print axioms Bamdp.GaitAgent.surge_one
