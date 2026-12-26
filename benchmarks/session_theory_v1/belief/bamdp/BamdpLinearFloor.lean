import BamdpLinearBody
import BamdpGait
import Mathlib.Analysis.InnerProductSpace.Positive

/-!
# Any known moves, axes not shared: what no agent gets below

The body of `BamdpLinearBody`, `Moves`: `x' = A x + B u + kick`, paid `x'·v - x'ᵀQx'/2 - uᵀRu/2`, `v` hidden, all else known, one unbroken life, no discount. `lacks_any` there has the loss of any agent as exact squares. Here is the other half: a floor, with no axes shared by `A`, `B`, `Q`, `R` and the spread `W` of the kicks. The agent may do anything on its record. The pay is seen as `± G`, `G ≥ Y` known, with the right mean.

**In short.** Known moves of any shape leave a floor by coverage as a matrix. By itself it lets the best place teach. But the settled best place is the slope of its own worth: it tells of `v` only what `v · E v` tells. In worlds worth the same it tells nothing, so there only strays and kicks tell, and strays are paid for. `√N` stays where a plane that matters is reached by no kick through the closed loop (given `Asks` and `push`).

**1. The matrix floor.**
* `act_floor`, `floor`: `3/32 · Σ tr (C r (J + cover r)⁻¹) ≤` the loss, in the mean over the prior. `C r` are the weights of `lacks_any`, `cover r` the mean of `Σ x xᵀ / Y²` over the places before. The prior is any that is `Soft J`, `J` being what it knows. The shift of `v` and the question put to the act are chosen each for itself, so nothing need be diagonal. The true van Trees bound would have `1/2` for `3/32`.
* `floor_box`: nothing left to suppose, for `v` in a box with tents, `J = 24 / ℓ²`, `Q ≥ 0`, `R > 0`; `loss_is` puts it as who is told less the agent.

**2. What the best place tells.**
* `settled_symm`, `settled_best`: for all `A`, `B`, `Q`, `R` the settled best place is `E v` with `E` symmetric. `settled_worth`: it is worth `v · E v / 2` an act.
* `level_act`: in worlds `c + ρ Σ dir · f` with `v · E v` alike (`Planes`), an act's loss is at least `3/32 · γ (mY)² / (3/8 · (mY/ρ)² + shown)`, and `shown` counts only how far places lay **from the best one**, seen in the planes.
* `strays`, `level_floor`: that distance is paid for by the loss itself, but for the way there (`d₀`, `T`) and what kicks bring (`ω` an act). So `Σ_j a / (e + 12 κ Λ / (1 - θ)² + 2 ω j / (1 - θ)) ≤ Λ`.
* `level_root`: no kicks there: `Λ ≥ (1 - θ) m Y √(γ N / (256 κ))`.
* `free_floor`, `free_root`: all of it worked out for `R = 0`, `B` with an inverse, any `A`, any `Q > 0`, any `W`. The best place is `Q⁻¹ v`; dead planes cost `m Y √(N / 512)`.
* `asks_of`: `Asks` holds where the weights `C n` see the planes and not too weakly.

**3. What kicks reach.**
* `reach`: if `W (Lᵀ)ⁱ w = 0` for `i < d` then for all `i`. That is what can't be controlled in `(L, W)`, `L` the closed loop.
* `quiet_dead`, `Dead.felt`: planes in that part get nothing from kicks, `ω = 0`, where the closed loop is the same at every `n`. With `R > 0` it changes with `n`, and `Dead` is to be shown for each.

**What it does not say.**
* No agent, so nothing on when the floor is met.
* `Planes` have two dimensions each. For one dead direction alone the order is `N^(1/4)` in the mean, shown from both sides in `review/untilwrong/UntilWrongLinearFloor.lean` (`quarter`).
* With `|v|` known too, two dimensions and `E` not round, there is no circle of worlds left, and nothing here applies.
* `level_floor` supposes `Asks` (the acts matter for the planes at all `n`), `push` and a bounded drift `T`. They are met in `free_floor` and, with `R > 0`, in `round_root`; `T` is always bounded (`way_bounded`; both in the review file). `Asks` shuts out bodies whose acts reach the paid place only after two steps.
* The weights `m²` need `m` planes, so a dead part of `d'` dimensions gives at most `m = d' / 2` of them.
* `cover` in 1 is a mean over the prior and all lives, and counts kicks, strays and best places alike.
* Kicks take finitely many values and are not chosen. Moves are known.

From memory: the van Trees inequality (Gill and Levit 1995), two-world floors for linear bandits, controllability after Kalman.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LinearFloor
open Ladder LossyMemory NearBest LinearBody
open Gait hiding life

/-! ### The life -/

section Body
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X]

/-- The chance in the moves: finitely many kicks, of any joint law, 0 in the mean. Its spread is `W`. -/
structure Kicks (k X : Type*) [Fintype X] where
  c : X → ℝ
  ε : X → k → ℝ
  nn : ∀ x, 0 ≤ c x
  one : ∑ x, c x = 1
  mid : ∀ i, ∑ x, c x * ε x i = 0

/-- How they spread. -/
def Kicks.W (χ : Kicks k X) : Matrix k k ℝ := fun i j => ∑ x, χ.c x * (χ.ε x i * χ.ε x j)

variable (D : Moves k u) (χ : Kicks k X)

/-- The place come to. -/
def lands (x : k → ℝ) (a : u → ℝ) (o : X) : k → ℝ := D.A *ᵥ x + D.B *ᵥ a + χ.ε o

/-- The mean pay beside the size of what is seen, held within a half. -/
noncomputable def lean (G : (k → ℝ) → (u → ℝ) → ℝ) (v : k → ℝ) (z : k → ℝ) (a : u → ℝ) : ℝ := max (-(1 / 2)) (min (1 / 2) (D.pays v a z / G z a))

lemma lean_le (G : (k → ℝ) → (u → ℝ) → ℝ) (v z a) : |lean D G v z a| ≤ 1 / 2 :=
  abs_le.2 ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩

/-- **The life.** The body goes by `A`, `B` and the kicks; what an act pays is seen as `± G`, `G` a known size that may hang on the place come to and the act. Where `G` has room the pay is right in the mean (`walks`). -/
noncomputable def life (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (v : k → ℝ) : Life H (u → ℝ) (X × Bool) where
  p h a o := χ.c o.1 * ((1 + (if o.2 then 1 else -1) * lean D G v (lands D χ (b h) a o.1) a) / 2)
  next := nx
  pay h a o := (if o.2 then 1 else -1) * G (lands D χ (b h) a o.1) a
  nn h a o := by
    have := abs_le.1 (lean_le D G v (lands D χ (b h) a o.1) a)
    refine mul_nonneg (χ.nn _) ?_
    split_ifs <;> linarith
  one h a := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun x _ => ?_) χ.one
    rw [Fintype.sum_bool]; simp only [ite_true, Bool.false_eq_true, ite_false]; ring

variable {D χ} {G : (k → ℝ) → (u → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H} {v : k → ℝ}

lemma mean_kick (h a) (F : X → ℝ) : ∑ o, (life D χ G b nx v).p h a o * F o.1 = ∑ x, χ.c x * F x := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun x _ => ?_
  rw [Fintype.sum_bool]; simp only [life, ite_true, Bool.false_eq_true, ite_false]; ring

/-- `v` is a world for which the seen pay has room. -/
def Room (D : Moves k u) (G : (k → ℝ) → (u → ℝ) → ℝ) (v : k → ℝ) : Prop := ∀ z a, |D.pays v a z| ≤ G z a / 2

/-- It is a life of the body in `BamdpLinearBody`, so `lacks_any` holds. -/
lemma walks (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (hG : ∀ z a, 0 < G z a) (hv : Room D G v) : D.Walks (life D χ G b nx v) b χ.W v where
  mean h a j := by
    have e : ∀ o, (life D χ G b nx v).p h a o * b ((life D χ G b nx v).next h a o) j = (life D χ G b nx v).p h a o * (fun x => (D.A *ᵥ b h + D.B *ᵥ a) j + χ.ε x j) o.1 := fun o => by
      change _ * b (nx h a o) j = _; rw [hb]; rfl
    refine (sum_congr rfl fun o _ => e o).trans ((mean_kick (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (v := v) h a fun x => (D.A *ᵥ b h + D.B *ᵥ a) j + χ.ε x j).trans ?_); simp only [mul_add, sum_add_distrib, ← sum_mul, χ.one, χ.mid]; ring
  spread h a i j := by
    have e : ∀ o, (life D χ G b nx v).p h a o * ((b ((life D χ G b nx v).next h a o) i - (D.A *ᵥ b h + D.B *ᵥ a) i) * (b ((life D χ G b nx v).next h a o) j - (D.A *ᵥ b h + D.B *ᵥ a) j)) =
        (life D χ G b nx v).p h a o * (fun x => χ.ε x i * χ.ε x j) o.1 := fun o => by
      change _ * ((b (nx h a o) i - _) * (b (nx h a o) j - _)) = _; rw [hb]; simp only [lands, Pi.add_apply]; ring
    exact (sum_congr rfl fun o _ => e o).trans (mean_kick (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (v := v) h a fun x => χ.ε x i * χ.ε x j)
  pay h a := by
    have e : ∀ o, (life D χ G b nx v).p h a o * D.pays v a (b ((life D χ G b nx v).next h a o)) = (life D χ G b nx v).p h a o * (fun x => D.pays v a (lands D χ (b h) a x)) o.1 := fun o => by
      change _ * D.pays v a (b (nx h a o)) = _; rw [hb]
    refine Eq.trans ?_ ((sum_congr rfl fun o _ => e o).trans (mean_kick (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (v := v) h a fun x => D.pays v a (lands D χ (b h) a x))).symm
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun x _ => ?_
    have h0 := hG (lands D χ (b h) a x) a
    have h1 : lean D G v (lands D χ (b h) a x) a = D.pays v a (lands D χ (b h) a x) / G (lands D χ (b h) a x) a := by
      have h2 := abs_le.1 (hv (lands D χ (b h) a x) a)
      rw [lean, min_eq_right (by rw [div_le_iff₀ h0]; linarith), max_eq_right (by rw [le_div_iff₀ h0]; linarith)]
    rw [Fintype.sum_bool]; simp only [life, ite_true, Bool.false_eq_true, ite_false, h1]; field_simp; ring

/-- A pay tells two worlds apart by the place alone. -/
lemma lean_near {Y : ℝ} (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (v v' z a) : (lean D G v z a - lean D G v' z a) ^ 2 ≤ (z ⬝ᵥ (v - v')) ^ 2 / Y ^ 2 := by
  have h0 := hG z a
  have h1 : |lean D G v z a - lean D G v' z a| ≤ |D.pays v a z / G z a - D.pays v' a z / G z a| :=
    (abs_max_sub_max_le_max _ _ _ _).trans (max_le (by simp) ((abs_min_sub_min_le_max _ _ _ _).trans (max_le (by simp) le_rfl)))
  have h2 : D.pays v a z / G z a - D.pays v' a z / G z a = z ⬝ᵥ (v - v') / G z a := by rw [← sub_div]; simp only [Moves.pays, dotProduct_sub]; ring
  rw [h2] at h1
  refine (sq_le_sq.2 h1).trans ?_
  rw [div_pow]; exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (pow_le_pow_left₀ hY.le h0 2)

/-- What one act takes from what two worlds have in common. -/
lemma tells {Y : ℝ} (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (v v' : k → ℝ) (h : H) (a : u → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    har p q - har p q * (∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ (v - v')) ^ 2) / (3 * Y ^ 2) ≤ ∑ o, har (p * (life D χ G b nx v).p h a o) (q * (life D χ G b nx v').p h a o) := by
  rw [Fintype.sum_prod_type]
  have e1 : har p q - har p q * (∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ (v - v')) ^ 2) / (3 * Y ^ 2) = ∑ x, χ.c x * (har p q - har p q * ((lands D χ (b h) a x ⬝ᵥ (v - v')) ^ 2 / Y ^ 2) / 3) := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, χ.one, one_mul, mul_sum, sum_div]
    congr 1; exact sum_congr rfl fun x _ => by field_simp
  rw [e1]
  refine sum_le_sum fun x _ => ?_
  set z := lands D χ (b h) a x with hz
  have h1 := har_step hp hq (lean_le D G v z a) (lean_le D G v' z a)
  have h2 := mul_le_mul_of_nonneg_left (lean_near (D := D) hY hG v v' z a) (har_nonneg hp hq)
  have h3 := mul_le_mul_of_nonneg_left ((sub_le_sub_left (div_le_div_of_nonneg_right h2 (by norm_num : (0 : ℝ) ≤ 3)) _).trans h1) (χ.nn x)
  refine h3.trans (le_of_eq ?_)
  rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
  simp only [life, ite_true, Bool.false_eq_true, ite_false, ← hz]
  congr 2 <;> ring

variable (D χ G b nx) in
lemma p_cont (h a o) : Continuous fun v => (life D χ G b nx v).p h a o := by
  have h1 : ∀ z : k → ℝ, Continuous fun v : k → ℝ => D.pays v a z := fun z => by unfold Moves.pays; fun_prop
  simp only [life, lean]
  have h2 := h1 (lands D χ (b h) a o.1)
  fun_prop

/-- Everything is continuous in the world. -/
lemma toll_cont {Ω : Type*} [TopologicalSpace Ω] {V : Ω → k → ℝ} (hV : Continuous V) (σ : ℕ → H → u → ℝ) {e : Ω → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) :
    ∀ n h, Continuous fun t => toll (life D χ G b nx (V t)) σ (e t) n h
  | 0, _ => continuous_const
  | n + 1, h => (he n h).add (continuous_finsetSum _ fun o _ => ((p_cont D χ G b nx _ _ o).comp hV).mul (toll_cont hV σ he n _))
end Body

/-! ### Any agent, any known moves: the matrix floor -/

section Matrix
open MeasureTheory
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X] {D : Moves k u} {χ : Kicks k X} {G : (k → ℝ) → (u → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H} {Y : ℝ}

/-- How the best act hangs on `v`. -/
noncomputable def aims (D : Moves k u) (n : ℕ) : Matrix u k ℝ := (D.M n)⁻¹ * (D.Bᵀ * (1 + D.lead n))

lemma C_aims {D : Moves k u} {n : ℕ} (hM : (D.M n).PosDef) : D.C n = (aims D n)ᵀ * D.M n * aims D n := by
  have uM : IsUnit (D.M n).det := (isUnit_iff_isUnit_det _).1 hM.isUnit
  rw [Moves.C, aims]
  generalize D.Bᵀ * (1 + D.lead n) = E
  rw [transpose_mul, transpose_nonsing_inv, D.M_symm]
  simp only [Matrix.mul_assoc]; rw [mul_nonsing_inv_cancel_left _ _ uM]

lemma best_sub (n) (x v v' : k → ℝ) : D.best n x v - D.best n x v' = aims D n *ᵥ (v - v') := by
  rw [Moves.best, Moves.best, ← mulVec_sub, ← mulVec_sub, aims, ← mulVec_mulVec, ← mulVec_mulVec, mulVec_sub (1 + D.lead n)]; congr 2; abel

/-- What an act loses, by `BamdpLinearBody.lacks_any`. -/
noncomputable def loss (D : Moves k u) (b : H → k → ℝ) (v : k → ℝ) (n : ℕ) (h : H) (a : u → ℝ) : ℝ := (a - D.best n (b h) v) ⬝ᵥ D.M n *ᵥ (a - D.best n (b h) v) / 2

/-- **A prior that is nowhere sharp**: `J` bounds how fast it can turn into itself moved by `w`. For a density with a derivative `J` may be its Fisher information. -/
structure Soft (J : Matrix k k ℝ) (g : (k → ℝ) → ℝ) : Prop where
  cont : Continuous g
  nn : ∀ v, 0 ≤ g v
  ends : HasCompactSupport g
  one : ∫ v, g v = 1
  soft : ∀ w : k → ℝ, 1 / 2 - w ⬝ᵥ J *ᵥ w / 8 ≤ ∫ v, har (g v) (g (v + w))

/-- What a place come to has told, in the mean over the kicks: its square, by `Y²`. -/
noncomputable def told (D : Moves k u) (χ : Kicks k X) (b : H → k → ℝ) (Y : ℝ) (i j : k) (h : H) (a : u → ℝ) : ℝ := (∑ x, χ.c x * (lands D χ (b h) a x i * lands D χ (b h) a x j)) / Y ^ 2

/-- **The coverage** when `r` acts are to come after the next one, `E Σ x xᵀ / Y²` over the places come to so far, in the mean over the prior too. A number for each pair, known beforehand for each agent. -/
noncomputable def cover (D : Moves k u) (χ : Kicks k X) (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (Y : ℝ) (g : (k → ℝ) → ℝ) (σ : ℕ → H → u → ℝ) (N r : ℕ) (h₀ : H) : Matrix k k ℝ :=
  fun i j => ∫ v, g v * toll (life D χ G b nx v) σ (ere r fun n h => told D χ b Y i j h (σ n h)) N h₀

variable {J : Matrix k k ℝ} {g : (k → ℝ) → ℝ}

lemma Soft.fine (S : Soft J g) {f : (k → ℝ) → ℝ} (hf : Continuous f) : Integrable fun v => g v * f v :=
  (S.cont.mul hf).integrable_of_hasCompactSupport S.ends.mul_right

lemma har_first {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : har p q ≤ p := by
  rcases (add_nonneg hp hq).eq_or_lt with h | h
  · rw [har, ← h]; simp [hp]
  · rw [har, div_le_iff₀ h]; nlinarith [mul_nonneg hp hp]

lemma Soft.har_fine (S : Soft J g) (w : k → ℝ) : Integrable fun v => har (g v) (g (v + w)) := by
  have h1 : Integrable g := S.cont.integrable_of_hasCompactSupport S.ends
  have c2 : Continuous fun v => g (v + w) := S.cont.comp (continuous_id.add continuous_const)
  refine h1.mono' ?_ (Filter.Eventually.of_forall fun v => ?_)
  · have : Measurable fun v => har (g v) (g (v + w)) := (S.cont.measurable.mul c2.measurable).div (S.cont.measurable.add c2.measurable)
    exact this.aestronglyMeasurable
  · rw [Real.norm_of_nonneg (har_nonneg (S.nn _) (S.nn _))]; exact har_first (S.nn _) (S.nn _)

lemma told_dot (w : k → ℝ) (h : H) (a : u → ℝ) : (∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ w) ^ 2) / Y ^ 2 = ∑ i, ∑ j, w i * w j * told D χ b Y i j h a := by
  have e : ∀ x, (lands D χ (b h) a x ⬝ᵥ w) ^ 2 = ∑ i, ∑ j, w i * w j * (lands D χ (b h) a x i * lands D χ (b h) a x j) := fun x => by
    rw [sq, dotProduct, sum_mul_sum]; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  simp only [e, told, mul_sum, sum_div, mul_div_assoc']
  rw [sum_comm]; refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]; exact sum_congr rfl fun j _ => sum_congr rfl fun x _ => by ring

lemma told_cont {f : (k → ℝ) → ℕ → H → ℝ} (r : ℕ) (hf : ∀ n h, Continuous fun v => f v n h) (n h) : Continuous fun v => ere r (f v) n h := by unfold ere; split_ifs; exacts [hf _ _, continuous_const]
lemma only_cont {f : (k → ℝ) → ℕ → H → ℝ} (r : ℕ) (hf : ∀ n h, Continuous fun v => f v n h) (n h) : Continuous fun v => only r (f v) n h := by unfold only; split_ifs; exacts [hf _ _, continuous_const]

/-- The coverage along `w`, as a mean over lives. -/
lemma cover_along (S : Soft J g) (σ : ℕ → H → u → ℝ) (N r : ℕ) (h₀ : H) (w : k → ℝ) :
    w ⬝ᵥ cover D χ G b nx Y g σ N r h₀ *ᵥ w = ∫ v, g v * toll (life D χ G b nx v) σ (ere r fun n h => (∑ x, χ.c x * (lands D χ (b h) (σ n h) x ⬝ᵥ w) ^ 2) / Y ^ 2) N h₀ := by
  have c : ∀ i j, Continuous fun v => toll (life D χ G b nx v) σ (ere r fun n h => told D χ b Y i j h (σ n h)) N h₀ := fun i j =>
    toll_cont (V := id) continuous_id σ (e := fun _ => ere r fun n h => told D χ b Y i j h (σ n h)) (fun _ _ => continuous_const) N h₀
  have e : ∀ v, g v * toll (life D χ G b nx v) σ (ere r fun n h => (∑ x, χ.c x * (lands D χ (b h) (σ n h) x ⬝ᵥ w) ^ 2) / Y ^ 2) N h₀ =
      ∑ i, ∑ j, w i * w j * (g v * toll (life D χ G b nx v) σ (ere r fun n h => told D χ b Y i j h (σ n h)) N h₀) := fun v => by
    have : (ere r fun n h => (∑ x, χ.c x * (lands D χ (b h) (σ n h) x ⬝ᵥ w) ^ 2) / Y ^ 2) = fun n h => ∑ i, ∑ j, w i * w j * ere r (fun n h => told D χ b Y i j h (σ n h)) n h := by
      funext n h; unfold ere; split_ifs
      · exact told_dot w h _
      · simp
    rw [this, toll_sum, mul_sum]; refine sum_congr rfl fun i _ => ?_
    rw [toll_sum, mul_sum]; refine sum_congr rfl fun j _ => ?_
    rw [toll_mul]; ring
  simp only [e]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (S.fine (c i j)).const_mul _]
  simp only [dotProduct, mulVec, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => (S.fine (c i j)).const_mul _]
  refine sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, cover]; ring

/-- **Two worlds, `v` and `v + w`, and one question `l` put to the act.** `w` is free, and needn't be what `l` asks about. -/
lemma one_test (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (S : Soft J g) (σ : ℕ → H → u → ℝ) (r n : ℕ) (h₀ : H) (l : u → ℝ) (w : k → ℝ) :
    (l ⬝ᵥ aims D r *ᵥ w) ^ 2 / 2 * (1 / 2 - w ⬝ᵥ J *ᵥ w / 8 - w ⬝ᵥ cover D χ G b nx Y g σ (r + 1 + n) r h₀ *ᵥ w / 6) ≤
      ∫ v, g v * toll (life D χ G b nx v) σ (only r fun n h => (l ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (r + 1 + n) h₀ := by
  set q := (l ⬝ᵥ aims D r *ᵥ w) ^ 2 with hq
  set tl : H → (u → ℝ) → ℝ := fun h a => (∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ w) ^ 2) / Y ^ 2 with htl
  have tl0 : ∀ h a, 0 ≤ tl h a := fun h a => div_nonneg (sum_nonneg fun x _ => mul_nonneg (χ.nn x) (sq_nonneg _)) (sq_nonneg _)
  set A := fun v => toll (life D χ G b nx v) σ (only r fun n h => (l ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (r + 1 + n) h₀ with hA
  set B := fun v => toll (life D χ G b nx v) σ (ere r fun n h => 1 / 12 * tl h (σ n h)) (r + 1 + n) h₀ with hB
  have key : ∀ v, q * har (g v) (g (v + w)) ≤ (g v * A v + g (v + w) * A (v + w)) + q * (g v * B v + g (v + w) * B (v + w)) := fun v => by
    refine pair_one (L := life D χ G b nx v) (L' := life D χ G b nx (v + w)) (σ := σ) rfl (e := fun h a => (l ⬝ᵥ (a - D.best r (b h) v)) ^ 2) (e' := fun h a => (l ⬝ᵥ (a - D.best r (b h) (v + w))) ^ 2)
      (i := fun h a => 1 / 12 * tl h a) (i' := fun h a => 1 / 12 * tl h a) (D := q) (sq_nonneg _) (fun _ _ => sq_nonneg _) (fun _ _ => sq_nonneg _) (fun h a => mul_nonneg (by norm_num) (tl0 h a)) (fun h a => mul_nonneg (by norm_num) (tl0 h a))
      (fun h a p p' hp hp' => ?_) (fun h a p p' hp hp' => ?_) r n h₀ (g v) (g (v + w)) (S.nn _) (S.nn _)
    · have h1 := har_sq hp hp' (x := l ⬝ᵥ (a - D.best r (b h) v)) (y := -(l ⬝ᵥ (a - D.best r (b h) (v + w))))
      have h2 : l ⬝ᵥ (a - D.best r (b h) v) + -(l ⬝ᵥ (a - D.best r (b h) (v + w))) = l ⬝ᵥ aims D r *ᵥ w := by
        have h3 := best_sub (D := D) r (b h) (v + w) v
        rw [add_sub_cancel_left] at h3
        rw [← h3]; simp only [dotProduct_sub]; ring
      rw [h2, neg_sq] at h1
      linarith
    · refine le_trans ?_ (tells (D := D) (χ := χ) (b := b) (nx := nx) hY hG v (v + w) h a hp hp')
      have h1 := mul_le_mul_of_nonneg_right (har_le hp hp') (tl0 h a)
      have h2 : ∀ x, (lands D χ (b h) a x ⬝ᵥ (v - (v + w))) ^ 2 = (lands D χ (b h) a x ⬝ᵥ w) ^ 2 := fun x => by rw [sub_add_cancel_left, dotProduct_neg, neg_sq]
      simp only [h2]
      have h3 : har p p' * (∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ w) ^ 2) / (3 * Y ^ 2) = har p p' * tl h a / 3 := by simp only [htl]; field_simp
      rw [h3]; linarith
  have bc : Continuous fun v => D.best r (b h₀) v := by unfold Moves.best; fun_prop
  have cA : Continuous A := toll_cont (V := id) continuous_id σ (e := fun v => only r fun n h => (l ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (only_cont r fun n h => by
    have : Continuous fun v => D.best r (b h) v := by unfold Moves.best; fun_prop
    fun_prop) _ h₀
  have cB : Continuous B := toll_cont (V := id) continuous_id σ (e := fun _ => ere r fun n h => 1 / 12 * tl h (σ n h)) (fun _ _ => continuous_const) _ h₀
  have iA := S.fine cA
  have iB := S.fine cB
  have iA' : Integrable fun v => g (v + w) * A (v + w) := iA.comp_add_right w
  have iB' : Integrable fun v => g (v + w) * B (v + w) := iB.comp_add_right w
  have h1 : ∫ v, q * har (g v) (g (v + w)) ≤ ∫ v, ((g v * A v + g (v + w) * A (v + w)) + q * (g v * B v + g (v + w) * B (v + w))) :=
    integral_mono ((S.har_fine w).const_mul q) ((iA.add iA').add ((iB.add iB').const_mul q)) key
  rw [integral_const_mul, integral_add (f := fun v => g v * A v + g (v + w) * A (v + w)) (g := fun v => q * (g v * B v + g (v + w) * B (v + w))) (iA.add iA') ((iB.add iB').const_mul q), integral_const_mul, integral_add iA iA', integral_add iB iB',
    integral_add_right_eq_self (fun v => g v * A v) w, integral_add_right_eq_self (fun v => g v * B v) w] at h1
  have h2 : ∫ v, g v * B v = 1 / 12 * (w ⬝ᵥ cover D χ G b nx Y g σ (r + 1 + n) r h₀ *ᵥ w) := by
    rw [cover_along S, ← integral_const_mul]; congr 1; funext v
    have : (ere r fun n h => 1 / 12 * tl h (σ n h)) = fun n h => 1 / 12 * ere r (fun n h => tl h (σ n h)) n h := by funext n h; unfold ere; split_ifs <;> simp
    simp only [hB, this, toll_mul]; ring
  have h3 := mul_le_mul_of_nonneg_left (S.soft w) (sq_nonneg (l ⬝ᵥ aims D r *ᵥ w))
  rw [h2] at h1; rw [← hq] at h3
  linarith

/-- What the acts lose that have `r` acts after them, in the mean over the prior. -/
noncomputable def owes (D : Moves k u) (χ : Kicks k X) (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (g : (k → ℝ) → ℝ) (σ : ℕ → H → u → ℝ) (N r : ℕ) (h₀ : H) : ℝ :=
  ∫ v, g v * toll (life D χ G b nx v) σ (only r fun n h => loss D b v n h (σ n h)) N h₀

/-- **One act.** With `P = J + ` coverage, any agent's act loses at least `3/32 · tr (C P⁻¹)`. -/
theorem act_floor (hM : ∀ n, (D.M n).PosDef) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hJ : J.PosDef) (S : Soft J g) (σ : ℕ → H → u → ℝ) (r n : ℕ) (h₀ : H) :
    3 / 32 * (D.C r * (J + cover D χ G b nx Y g σ (r + 1 + n) r h₀)⁻¹).trace ≤ owes D χ G b nx g σ (r + 1 + n) r h₀ := by
  set R := cover D χ G b nx Y g σ (r + 1 + n) r h₀ with hR
  have symR : Rᵀ = R := by
    ext i j; simp only [hR, transpose_apply, cover, told]
    congr 1; funext v; congr 2; funext n h; congr 1; funext n h; congr 1; exact sum_congr rfl fun x _ => by ring
  have R0 : ∀ w, 0 ≤ w ⬝ᵥ R *ᵥ w := fun w => by
    rw [hR, cover_along S]
    exact integral_nonneg fun v => mul_nonneg (S.nn v) (toll_nn (ere_nn fun n h => div_nonneg (sum_nonneg fun x _ => mul_nonneg (χ.nn x) (sq_nonneg _)) (sq_nonneg _)) _ _)
  have hP : (J + R).PosDef := hJ.add_posSemidef (.of_dotProduct_mulVec_nonneg (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, symR]) fun w => by simpa using R0 w)
  set P := J + R with hPd
  obtain ⟨c, l, hl⟩ := posSemidef_iff_eq_sum_vecMulVec.1 (hM r).posSemidef
  have quad : ∀ e : u → ℝ, e ⬝ᵥ D.M r *ᵥ e = ∑ i, (l i ⬝ᵥ e) ^ 2 := fun e => by
    rw [hl, sum_mulVec, dotProduct_sum]; refine sum_congr rfl fun i _ => ?_
    rw [vecMulVec_mulVec]; simp [dotProduct_smul, sq, dotProduct_comm]
  set f : Fin c → k → ℝ := fun i => (aims D r)ᵀ *ᵥ l i with hf
  have fd : ∀ i w, l i ⬝ᵥ aims D r *ᵥ w = f i ⬝ᵥ w := fun i w => by rw [hf, dotProduct_mulVec, ← mulVec_transpose]
  have each : ∀ i, 3 / 16 * (f i ⬝ᵥ P⁻¹ *ᵥ f i) ≤ ∫ v, g v * toll (life D χ G b nx v) σ (only r fun n h => (l i ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (r + 1 + n) h₀ := fun i => by
    set q := f i ⬝ᵥ P⁻¹ *ᵥ f i with hq
    have q0 : 0 ≤ q := by simpa using hP.inv.posSemidef.dotProduct_mulVec_nonneg (f i)
    rcases q0.eq_or_lt with h | h
    · rw [← h, mul_zero]; exact integral_nonneg fun v => mul_nonneg (S.nn v) (toll_nn (only_nn fun _ _ => sq_nonneg _) _ _)
    have hs : 0 ≤ 3 / (2 * q) := by positivity
    set s := √(3 / (2 * q)) with hsd
    have s2 : s ^ 2 = 3 / (2 * q) := Real.sq_sqrt hs
    refine le_trans ?_ (one_test (D := D) (χ := χ) (b := b) (nx := nx) hY hG S σ r n h₀ (l i) (s • P⁻¹ *ᵥ f i))
    have e1 : l i ⬝ᵥ aims D r *ᵥ (s • P⁻¹ *ᵥ f i) = s * q := by rw [fd, dotProduct_smul, smul_eq_mul]
    have e2 : (s • P⁻¹ *ᵥ f i) ⬝ᵥ J *ᵥ (s • P⁻¹ *ᵥ f i) + (s • P⁻¹ *ᵥ f i) ⬝ᵥ R *ᵥ (s • P⁻¹ *ᵥ f i) = 3 / 2 := by
      have pp : P *ᵥ (P⁻¹ *ᵥ f i) = f i := by rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 hP.isUnit), one_mulVec]
      rw [← dotProduct_add, ← add_mulVec, ← hPd, mulVec_smul, pp, smul_dotProduct, dotProduct_smul, dotProduct_comm, ← hq, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, s2]
      field_simp
    have J0 : 0 ≤ (s • P⁻¹ *ᵥ f i) ⬝ᵥ J *ᵥ (s • P⁻¹ *ᵥ f i) := by simpa using hJ.posSemidef.dotProduct_mulVec_nonneg (s • P⁻¹ *ᵥ f i)
    rw [e1, mul_pow, s2, ← hR]
    have e3 : 3 / (2 * q) * q ^ 2 / 2 = 3 / 4 * q := by field_simp; ring
    rw [e3]
    have := mul_le_mul_of_nonneg_left (show (1 : ℝ) / 4 ≤ 1 / 2 - (s • P⁻¹ *ᵥ f i) ⬝ᵥ J *ᵥ (s • P⁻¹ *ᵥ f i) / 8 - (s • P⁻¹ *ᵥ f i) ⬝ᵥ R *ᵥ (s • P⁻¹ *ᵥ f i) / 6 by linarith) (by positivity : 0 ≤ 3 / 4 * q)
    linarith
  have tr : (D.C r * P⁻¹).trace = ∑ i, f i ⬝ᵥ P⁻¹ *ᵥ f i := by
    rw [C_aims (hM r), hl]
    simp only [Matrix.mul_sum, Matrix.sum_mul, trace_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [mul_vecMulVec, vecMulVec_mul, vecMulVec_mul, trace_vecMulVec, star_trivial, ← mulVec_transpose (aims D r)]
    change f i ⬝ᵥ f i ᵥ* P⁻¹ = _
    exact (dotProduct_comm _ _).trans (dotProduct_mulVec (f i) P⁻¹ (f i)).symm
  have cont : ∀ i, Continuous fun v => toll (life D χ G b nx v) σ (only r fun n h => (l i ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (r + 1 + n) h₀ := fun i =>
    toll_cont (V := id) continuous_id σ (e := fun v => only r fun n h => (l i ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (only_cont r fun n h => by
      have : Continuous fun v => D.best r (b h) v := by unfold Moves.best; fun_prop
      fun_prop) _ h₀
  have split : owes D χ G b nx g σ (r + 1 + n) r h₀ = 1 / 2 * ∑ i, ∫ v, g v * toll (life D χ G b nx v) σ (only r fun n h => (l i ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) (r + 1 + n) h₀ := by
    rw [owes, ← integral_finsetSum _ fun i _ => S.fine (cont i), ← integral_const_mul]
    congr 1; funext v
    rw [← mul_sum, ← toll_sum]
    have : (only r fun n h => loss D b v n h (σ n h)) = fun n h => 1 / 2 * ∑ i, only r (fun n h => (l i ⬝ᵥ (σ n h - D.best r (b h) v)) ^ 2) n h := by
      funext n h; unfold only; split_ifs with hn
      · subst hn; change _ / 2 = _; rw [quad]; ring
      · simp
    rw [this, toll_mul]; ring
  rw [split, tr]
  have := sum_le_sum fun i (_ : i ∈ univ) => each i
  rw [← mul_sum] at this
  linarith

/-- **The matrix floor, for all `A`, `B`, `Q`, `R`, `W`, axes shared or not.** `P r = J + ` coverage when `r` acts are to come. Any agent on any record. -/
theorem floor (hM : ∀ n, (D.M n).PosDef) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hJ : J.PosDef) (S : Soft J g) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) :
    3 / 32 * ∑ r ∈ range N, (D.C r * (J + cover D χ G b nx Y g σ N r h₀)⁻¹).trace ≤ ∫ v, g v * toll (life D χ G b nx v) σ (fun n h => loss D b v n h (σ n h)) N h₀ := by
  have c : ∀ r, Continuous fun v => toll (life D χ G b nx v) σ (only r fun n h => loss D b v n h (σ n h)) N h₀ := fun r =>
    toll_cont (V := id) continuous_id σ (e := fun v => only r fun n h => loss D b v n h (σ n h)) (only_cont r fun n h => by unfold loss Moves.best; fun_prop) _ h₀
  have h1 : ∫ v, g v * toll (life D χ G b nx v) σ (fun n h => loss D b v n h (σ n h)) N h₀ = ∑ r ∈ range N, owes D χ G b nx g σ N r h₀ := by
    simp only [owes]
    rw [← integral_finsetSum _ fun r _ => S.fine (c r)]
    congr 1; funext v; rw [← mul_sum, toll_acts]
  rw [h1, mul_sum]
  refine sum_le_sum fun r hr => ?_
  have := act_floor (D := D) (χ := χ) (b := b) (nx := nx) hM hY hG hJ S σ r (N - 1 - r) h₀
  rwa [show r + 1 + (N - 1 - r) = N by have := mem_range.1 hr; omega] at this

/-- The left side of `floor`'s loss is what is lost beside who is told. -/
lemma loss_is (hM : ∀ n, (D.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (hG : ∀ z a, 0 < G z a) {v : k → ℝ} (hv : Room D G v) (σ : ℕ → H → u → ℝ) (N) (h₀ : H) :
    toll (life D χ G b nx v) σ (fun n h => loss D b v n h (σ n h)) N h₀ = D.tells χ.W v N (b h₀) - earn (life D χ G b nx v) σ N h₀ :=
  (Moves.lacks_any (fun n => (isUnit_iff_isUnit_det _).1 (hM n).isUnit) (walks hb hG hv) σ N h₀).symm
end Matrix

/-! ### Going to the best place tells nothing of what doesn't change its worth -/

section Level
open MeasureTheory
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X] {D : Moves k u} {χ : Kicks k X} {G : (k → ℝ) → (u → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H} {Y : ℝ}
variable {m : ℕ} {f : Fin m × Bool → k → ℝ} {E : Matrix k k ℝ} {c : k → ℝ} {ρ : ℝ}

/-- **Worlds that are worth the same**: `v = c + ρ (a point on `m` circles)`, in planes spanned by the `f`. -/
noncomputable def world (f : Fin m × Bool → k → ℝ) (c : k → ℝ) (ρ : ℝ) (t : Fin m → Circle) : k → ℝ := c + ρ • ∑ j, dir t j • f j

/-- The planes are at right angles and of unit length by `E`, where `E v` is a place; `c` is at right angles to them. So `v · E v` is alike in all these worlds. -/
structure Planes (E : Matrix k k ℝ) (f : Fin m × Bool → k → ℝ) (c : k → ℝ) : Prop where
  unit : ∀ i j, f i ⬝ᵥ E *ᵥ f j = if i = j then 1 else 0
  mid : ∀ i, f i ⬝ᵥ E *ᵥ c = 0

lemma world_cont : Continuous (world f c ρ) := by
  have : ∀ j, Continuous fun t : Fin m → Circle => dir t j := dir_cont
  unfold world; fun_prop

lemma world_dot (z : k → ℝ) (t) : z ⬝ᵥ world f c ρ t = z ⬝ᵥ c + ρ * ∑ j, dir t j * (z ⬝ᵥ f j) := by
  rw [world, dotProduct_add, dotProduct_smul, dotProduct_sum, smul_eq_mul]; simp only [dotProduct_smul, smul_eq_mul]

lemma Planes.at (P : Planes E f c) (t) (j) : f j ⬝ᵥ E *ᵥ world f c ρ t = ρ * dir t j := by
  rw [world, mulVec_add, dotProduct_add, P.mid, mulVec_smul, dotProduct_smul, mulVec_sum, dotProduct_sum]
  simp [mulVec_smul, dotProduct_smul, P.unit]

/-- **What the act can be asked**: `q n j` reads the act's guess of `v` along `f j`, and strays there cost at least `γ`. -/
structure Asks (D : Moves k u) (f : Fin m × Bool → k → ℝ) (q : ℕ → Fin m × Bool → u → ℝ) (γ : ℝ) : Prop where
  reads : ∀ n i j, q n i ⬝ᵥ aims D n *ᵥ f j = if i = j then 1 else 0
  costs : ∀ n (e : u → ℝ), γ * ∑ j, (q n j ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ D.M n *ᵥ e

/-- The place come to, read in the planes. -/
noncomputable def spot (f : Fin m × Bool → k → ℝ) (ρ : ℝ) (z : k → ℝ) : Fin m × Bool → ℝ := fun j => f j ⬝ᵥ z / ρ

/-- **What is told**: how far the place come to lies, in the planes, from where `v` is best lived. -/
noncomputable def strange (D : Moves k u) (χ : Kicks k X) (b : H → k → ℝ) (E : Matrix k k ℝ) (f : Fin m × Bool → k → ℝ) (v : k → ℝ) (h : H) (a : u → ℝ) : ℝ := ∑ x, χ.c x * ∑ j, (f j ⬝ᵥ (lands D χ (b h) a x - E *ᵥ v)) ^ 2

lemma off_spot (hρ : 0 < ρ) (P : Planes E f c) (z : k → ℝ) (t) : ∑ i, off (spot f ρ z) t i = (∑ j, (f j ⬝ᵥ (z - E *ᵥ world f c ρ t)) ^ 2) / ρ ^ 2 := by
  have e : ∀ j, spot f ρ z j - dir t j = f j ⬝ᵥ (z - E *ᵥ world f c ρ t) / ρ := fun j => by
    rw [dotProduct_sub, P.at, spot]; field_simp
  simp only [off, e, div_pow, Fintype.sum_prod_type, Fintype.sum_bool, sum_div, add_div]

/-- **On worlds that are worth the same, going to the best place tells nothing**: only how far one lands from it does. -/
lemma tells_level (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (t : Fin m → Circle) (i : Fin m) (w : Circle) (h : H) (a : u → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    har p q - (p * (ρ ^ 4 * (‖(w : ℂ) - 1‖ / √m) ^ 2 / (12 * Y ^ 2) * ∑ x, χ.c x * off (spot f ρ (lands D χ (b h) a x)) t i) + q * (ρ ^ 4 * (‖(w : ℂ) - 1‖ / √m) ^ 2 / (12 * Y ^ 2) * ∑ x, χ.c x * off (spot f ρ (lands D χ (b h) a x)) (turnBy i w * t) i)) ≤
      ∑ o, har (p * (life D χ G b nx (world f c ρ t)).p h a o) (q * (life D χ G b nx (world f c ρ (turnBy i w * t))).p h a o) := by
  set t' := turnBy i w * t with ht'
  set d := (‖(w : ℂ) - 1‖ / √m) ^ 2 with hd
  refine le_trans ?_ (tells (D := D) (χ := χ) (b := b) (nx := nx) hY hG (world f c ρ t) (world f c ρ t') h a hp hq)
  have g0 := har_nonneg hp hq
  have one : ∀ z : k → ℝ, har p q * (z ⬝ᵥ (world f c ρ t - world f c ρ t')) ^ 2 ≤ ρ ^ 4 * d / 4 * (p * off (spot f ρ z) t i + q * off (spot f ρ z) t' i) := fun z => by
    set y := spot f ρ z with hy
    have e1 : z ⬝ᵥ (world f c ρ t - world f c ρ t') = ρ ^ 2 * (y ⬝ᵥ dir t - y ⬝ᵥ dir t') := by
      have : ∀ t, ρ * ∑ j, dir t j * (z ⬝ᵥ f j) = ρ ^ 2 * (y ⬝ᵥ dir t) := fun t => by
        simp only [dotProduct, mul_sum]; refine sum_congr rfl fun j _ => ?_
        have : y j = (∑ i, z i * f j i) / ρ := by rw [hy, spot, dotProduct_comm]; rfl
        rw [this]; simp only [← mul_sum]; field_simp
      rw [dotProduct_sub, world_dot, world_dot, this, this]; ring
    have h5 : y ⬝ᵥ dir t - y ⬝ᵥ dir t' = (√(off y t' i) - √(off y t i)) * (√(off y t i) + √(off y t' i)) / 2 := by
      rw [turn_dot hm y t i w]
      have e2 := Real.sq_sqrt (off_nonneg y t i)
      have e3 := Real.sq_sqrt (off_nonneg y t' i)
      linarith
    have near : (√(off y t' i) - √(off y t i)) ^ 2 ≤ d := by
      rw [hd]; exact sq_le_sq' (by linarith [(abs_le.1 (turn_near y t i w)).1]) (abs_le.1 (turn_near y t i w)).2
    have s := har_sq hp hq (x := √(off y t i)) (y := √(off y t' i))
    rw [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at s
    rw [e1, h5]
    calc _ = ρ ^ 4 / 4 * ((√(off y t' i) - √(off y t i)) ^ 2 * (har p q * (√(off y t i) + √(off y t' i)) ^ 2)) := by ring
      _ ≤ ρ ^ 4 / 4 * (d * (p * off y t i + q * off y t' i)) := by gcongr
      _ = _ := by ring
  have h1 : har p q * (∑ x, χ.c x * (lands D χ (b h) a x ⬝ᵥ (world f c ρ t - world f c ρ t')) ^ 2) ≤ ∑ x, χ.c x * (ρ ^ 4 * d / 4 * (p * off (spot f ρ (lands D χ (b h) a x)) t i + q * off (spot f ρ (lands D χ (b h) a x)) t' i)) := by
    rw [mul_sum]; exact sum_le_sum fun x _ => by have := mul_le_mul_of_nonneg_left (one (lands D χ (b h) a x)) (χ.nn x); linarith
  have h2 := div_le_div_of_nonneg_right h1 (by positivity : 0 ≤ 3 * Y ^ 2)
  refine le_trans (le_of_eq ?_) (sub_le_sub_left h2 _)
  have : (∑ x, χ.c x * (ρ ^ 4 * d / 4 * (p * off (spot f ρ (lands D χ (b h) a x)) t i + q * off (spot f ρ (lands D χ (b h) a x)) t' i))) = ρ ^ 4 * d / 4 * (p * ∑ x, χ.c x * off (spot f ρ (lands D χ (b h) a x)) t i + q * ∑ x, χ.c x * off (spot f ρ (lands D χ (b h) a x)) t' i) := by
    simp only [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun x _ => by ring
  rw [this]; field_simp; ring

lemma off_cont (x : Fin m × Bool → ℝ) (i) : Continuous fun t : Fin m → Circle => off x t i := by
  unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)

/-- In the mean over these worlds: what is lost, -/
noncomputable def lost (D : Moves k u) (χ : Kicks k X) (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (f : Fin m × Bool → k → ℝ) (c : k → ℝ) (ρ : ℝ) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) : ℝ :=
  ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ ∂even m

/-- and what the acts have told that come before the last `r + 1`. -/
noncomputable def shown (D : Moves k u) (χ : Kicks k X) (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (E : Matrix k k ℝ) (f : Fin m × Bool → k → ℝ) (c : k → ℝ) (ρ : ℝ) (σ : ℕ → H → u → ℝ) (N r : ℕ) (h₀ : H) : ℝ :=
  ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => strange D χ b E f (world f c ρ t) h (σ n h)) N h₀ ∂even m

lemma strange_nn (v h a) : 0 ≤ strange D χ b E f v h a := sum_nonneg fun x _ => mul_nonneg (χ.nn x) (sum_nonneg fun _ _ => sq_nonneg _)
lemma strange_cont (h : H) (a) : Continuous fun t => strange D χ b E f (world f c ρ t) h a := by
  have := world_cont (f := f) (c := c) (ρ := ρ); unfold strange; fun_prop
lemma loss_cont (n) (h : H) (a) : Continuous fun t => loss D b (world f c ρ t) n h a := by
  have := world_cont (f := f) (c := c) (ρ := ρ); unfold loss Moves.best; fun_prop

lemma ere_cont {e : (Fin m → Circle) → ℕ → H → ℝ} (r : ℕ) (hf : ∀ n h, Continuous fun v => e v n h) (n h) : Continuous fun v => ere r (e v) n h := by unfold ere; split_ifs; exacts [hf _ _, continuous_const]
lemma just_cont {e : (Fin m → Circle) → ℕ → H → ℝ} (r : ℕ) (hf : ∀ n h, Continuous fun v => e v n h) (n h) : Continuous fun v => only r (e v) n h := by unfold only; split_ifs; exacts [hf _ _, continuous_const]

/-- **One act, on worlds that are worth the same.** Of all it has been told only `shown` counts: how far it landed from the best place. That going there tells is not in it. Any body, any agent. -/
theorem level_act (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (P : Planes E f c) {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks D f q γ) (σ : ℕ → H → u → ℝ) (r n : ℕ) (h₀ : H) :
    3 / 32 * γ * (m * Y) ^ 2 / (3 / 8 * (m * Y / ρ) ^ 2 + shown D χ G b nx E f c ρ σ (r + 1 + n) r h₀) ≤
      ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss D b (world f c ρ t) n h (σ n h)) (r + 1 + n) h₀ ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  set T := shown D χ G b nx E f c ρ σ (r + 1 + n) r h₀ with hT
  have T0 : 0 ≤ T := integral_nonneg fun t => toll_nn (ere_nn fun _ _ => strange_nn _ _ _) _ _
  set K := 3 / 8 * (m * Y / ρ) ^ 2 with hK
  have K0 : 0 < K := by positivity
  set d := 3 * m * Y ^ 2 / (2 * ρ ^ 2 * (K + T)) with hd
  have d0 : 0 < d := by positivity
  have dm : d * m ≤ 4 := by
    rw [hd, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    have : ρ ^ 2 * K = 3 / 8 * (m * Y) ^ 2 := by rw [hK]; field_simp
    nlinarith [mul_nonneg (sq_nonneg ρ) T0]
  obtain ⟨w, hw⟩ := point (mul_nonneg d0.le hm'.le) dm
  have hw' : (‖(w : ℂ) - 1‖ / √m) ^ 2 = d := by rw [div_pow, hw, Real.sq_sqrt hm'.le]; field_simp
  set α : H → (u → ℝ) → Fin m × Bool → ℝ := fun h a j => q r j ⬝ᵥ (a - D.best r (b h) c) / ρ with hα
  have αe : ∀ h a t j, α h a j - dir t j = q r j ⬝ᵥ (a - D.best r (b h) (world f c ρ t)) / ρ := fun h a t j => by
    have h1 := best_sub (D := D) r (b h) (world f c ρ t) c
    have h2 : q r j ⬝ᵥ aims D r *ᵥ (world f c ρ t - c) = ρ * dir t j := by
      rw [world, add_sub_cancel_left, mulVec_smul, dotProduct_smul, mulVec_sum, dotProduct_sum]; simp [mulVec_smul, dotProduct_smul, A.reads]
    have h3 : a - D.best r (b h) (world f c ρ t) = (a - D.best r (b h) c) - aims D r *ᵥ (world f c ρ t - c) := by rw [← h1]; abel
    rw [h3, dotProduct_sub, h2, hα]; field_simp
  set I : (Fin m → Circle) → Fin m → H → (u → ℝ) → ℝ := fun t i h a => ρ ^ 4 * d / (12 * Y ^ 2) * ∑ x, χ.c x * off (spot f ρ (lands D χ (b h) a x)) t i with hI
  have I0 : ∀ t i h a, 0 ≤ I t i h a := fun t i h a => mul_nonneg (by positivity) (sum_nonneg fun x _ => mul_nonneg (χ.nn x) (off_nonneg _ _ _))
  have cI : ∀ i h a, Continuous fun t => I t i h a := fun i h a => continuous_const.mul (continuous_finsetSum _ fun x _ => continuous_const.mul (off_cont (spot f ρ (lands D χ (b h) a x)) i))
  have hV := world_cont (f := f) (c := c) (ρ := ρ)
  have cir : ∀ i, d / 2 ≤ 2 * ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ ∂even m +
      d * (2 * ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ ∂even m) := fun i => by
    set A := fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ with hA
    set B := fun t => toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ with hB
    have key : ∀ t, d / 2 ≤ (A t + A (turnBy i w * t)) + d * (B t + B (turnBy i w * t)) := fun t => by
      have h1 := pair_one (L := life D χ G b nx (world f c ρ t)) (L' := life D χ G b nx (world f c ρ (turnBy i w * t))) (σ := σ) rfl (e := fun h a => off (α h a) t i) (e' := fun h a => off (α h a) (turnBy i w * t) i)
        (i := fun h a => I t i h a) (i' := fun h a => I (turnBy i w * t) i h a) (D := d) d0.le (fun _ _ => off_nonneg _ _ _) (fun _ _ => off_nonneg _ _ _) (I0 t i) (I0 _ i)
        (fun h a p p' hp hp' => by
          have := har_sq hp hp' (x := √(off (α h a) t i)) (y := √(off (α h a) (turnBy i w * t) i))
          rw [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at this
          refine le_trans ?_ this
          rw [mul_comm]
          exact mul_le_mul_of_nonneg_left (by rw [← hw']; exact pow_le_pow_left₀ (by positivity) (turn_far _ _ _ _) 2) (har_nonneg hp hp'))
        (fun h a p p' hp hp' => by
          have := tells_level (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (f := f) (c := c) hm hY hG hρ t i w h a hp hp'
          rwa [hw'] at this) r n h₀ 1 1 zero_le_one zero_le_one
      simp only [har] at h1
      change _ ≤ 1 * A t + 1 * A (turnBy i w * t) + d * (1 * B t + 1 * B (turnBy i w * t)) at h1
      linarith
    have cA : Continuous A := toll_cont hV σ (e := fun t => only r fun n h => off (α h (σ n h)) t i) (just_cont r fun _ _ => off_cont _ _) _ h₀
    have cB : Continuous B := toll_cont hV σ (e := fun t => ere r fun n h => I t i h (σ n h)) (ere_cont r fun _ _ => cI _ _ _) _ h₀
    have tc : Continuous fun t => turnBy i w * t := continuous_const.mul continuous_id
    have iA := fine cA
    have iB := fine cB
    have iA' : Integrable (fun t => A (turnBy i w * t)) (even m) := fine (cA.comp tc)
    have iB' : Integrable (fun t => B (turnBy i w * t)) (even m) := fine (cB.comp tc)
    have h1 : ∫ _, d / 2 ∂even m ≤ ∫ t, ((A t + A (turnBy i w * t)) + d * (B t + B (turnBy i w * t))) ∂even m :=
      integral_mono (integrable_const _) ((iA.add iA').add ((iB.add iB').const_mul d)) key
    rw [integral_add (f := fun t => A t + A (turnBy i w * t)) (g := fun t => d * (B t + B (turnBy i w * t))) (iA.add iA') ((iB.add iB').const_mul d), integral_const_mul, integral_add iA iA', integral_add iB iB',
      integral_mul_left_eq_self A (turnBy i w), integral_mul_left_eq_self B (turnBy i w)] at h1
    simp only [integral_const, probReal_univ, one_smul] at h1
    linarith
  have cA : ∀ i, Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ := fun i => toll_cont hV σ (e := fun t => only r fun n h => off (α h (σ n h)) t i) (just_cont r fun _ _ => off_cont _ _) _ h₀
  have cB : ∀ i, Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ := fun i => toll_cont hV σ (e := fun t => ere r fun n h => I t i h (σ n h)) (ere_cont r fun _ _ => cI _ _ _) _ h₀
  have cL : Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss D b (world f c ρ t) n h (σ n h)) (r + 1 + n) h₀ := toll_cont hV σ (e := fun t => only r fun n h => loss D b (world f c ρ t) n h (σ n h)) (just_cont r fun _ _ => loss_cont _ _ _) _ h₀
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => cir i
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← integral_finsetSum _ fun i _ => fine (cA i), ← integral_finsetSum _ fun i _ => fine (cB i), sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  set Λ := ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss D b (world f c ρ t) n h (σ n h)) (r + 1 + n) h₀ ∂even m with hΛ
  have h2 : ∫ t, ∑ i, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ ∂even m ≤ 2 / (γ * ρ ^ 2) * Λ := by
    rw [hΛ, ← integral_const_mul]
    refine integral_mono (fine (continuous_finsetSum _ fun i _ => cA i)) (fine (continuous_const.mul cL)) fun t => ?_
    simp only
    rw [← toll_sum, ← toll_mul]
    refine toll_mono (fun n h => ?_) _ _
    unfold only
    split_ifs with hn
    · subst hn
      have h3 := A.costs n (σ n h - D.best n (b h) (world f c ρ t))
      have h4 : ∑ i, off (α h (σ n h)) t i = (∑ j, (q n j ⬝ᵥ (σ n h - D.best n (b h) (world f c ρ t))) ^ 2) / ρ ^ 2 := by
        simp only [off, αe, div_pow, Fintype.sum_prod_type, Fintype.sum_bool, sum_div, add_div]
      rw [h4]; change _ ≤ 2 / (γ * ρ ^ 2) * (_ / 2); rw [div_le_iff₀ (by positivity)]
      calc _ = 1 / γ * (γ * ∑ j, (q n j ⬝ᵥ (σ n h - D.best n (b h) (world f c ρ t))) ^ 2) := by field_simp
        _ ≤ 1 / γ * _ := mul_le_mul_of_nonneg_left h3 (by positivity)
        _ = _ := by field_simp
    · simp
  have h3 : ∫ t, ∑ i, toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ ∂even m = ρ ^ 2 * d / (12 * Y ^ 2) * T := by
    rw [hT, shown, ← integral_const_mul]
    congr 1; funext t
    rw [← toll_sum, ← toll_mul]
    congr 1; funext n h
    unfold ere
    split_ifs
    · simp only [hI, ← mul_sum, strange]
      rw [sum_comm]; simp only [← mul_sum, off_spot hρ P]
      simp only [mul_sum]; refine sum_congr rfl fun x _ => ?_
      simp only [← mul_sum]; field_simp
    · simp
  rw [h3] at h1
  have h4 : d * (2 * (ρ ^ 2 * d / (12 * Y ^ 2) * T)) ≤ m * d / 4 := by
    have : 2 * (ρ ^ 2 * d / (12 * Y ^ 2) * T) = m / 4 * (T / (K + T)) := by rw [hd]; field_simp; ring
    rw [this]
    have h5 : T / (K + T) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
    have := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ d * (m / 4)); linarith
  have h6 : m * d / 4 ≤ 4 / (γ * ρ ^ 2) * Λ := by
    have : 2 * (2 / (γ * ρ ^ 2) * Λ) = 4 / (γ * ρ ^ 2) * Λ := by ring
    linarith
  have h7 := mul_le_mul_of_nonneg_left h6 (by positivity : 0 ≤ γ * ρ ^ 2 / 4)
  refine le_trans (le_of_eq ?_) (h7.trans (le_of_eq ?_))
  · rw [hd]; field_simp; ring
  · field_simp
end Level

section Ask
variable {k u : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] {m : ℕ}

/-- **When there are such questions**: where the weights `C n` see the planes, and not too weakly. -/
theorem asks_of {D : Moves k u} {f : Fin m × Bool → k → ℝ} {γ : ℝ} (hγ : 0 ≤ γ) (hM : ∀ n, (D.M n).PosDef) (y : ℕ → Fin m × Bool → k → ℝ) (reads : ∀ n i j, y n i ⬝ᵥ D.C n *ᵥ f j = if i = j then 1 else 0)
    (weak : ∀ n (s : Fin m × Bool → ℝ), γ * ((∑ j, s j • y n j) ⬝ᵥ D.C n *ᵥ ∑ j, s j • y n j) ≤ ∑ j, s j ^ 2) : Asks D f (fun n j => D.M n *ᵥ (aims D n *ᵥ y n j)) γ where
  reads n i j := by
    rw [← reads n i j, C_aims (hM n), dotProduct_comm, Moves.swap (D.M_symm n), Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec (y n i), vecMul_transpose]
  costs n e := by
    set s := fun j => (D.M n *ᵥ (aims D n *ᵥ y n j)) ⬝ᵥ e with hsd
    set w := aims D n *ᵥ ∑ j, s j • y n j with hw
    have e1 : w ⬝ᵥ D.M n *ᵥ e = ∑ j, s j ^ 2 := by
      rw [hw, mulVec_sum, sum_dotProduct]
      refine sum_congr rfl fun j _ => ?_
      rw [mulVec_smul, smul_dotProduct, Moves.swap (D.M_symm n), dotProduct_comm, smul_eq_mul, sq]
    have e2 : w ⬝ᵥ D.M n *ᵥ w = (∑ j, s j • y n j) ⬝ᵥ D.C n *ᵥ ∑ j, s j • y n j := by
      rw [C_aims (hM n), Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec (∑ j, s j • y n j), vecMul_transpose]
    have h1 : 0 ≤ (e - γ • w) ⬝ᵥ D.M n *ᵥ (e - γ • w) := by simpa using (hM n).posSemidef.dotProduct_mulVec_nonneg (e - γ • w)
    rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, Moves.swap (D.M_symm n) e w, e1, e2] at h1
    simp only [smul_eq_mul] at h1
    have := mul_le_mul_of_nonneg_left (weak n s) hγ
    linarith
end Ask

/-! ### What strays tell is paid for -/

section Paid
open MeasureTheory
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X] {D : Moves k u} {χ : Kicks k X} {G : (k → ℝ) → (u → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H} {Y : ℝ}
variable {m : ℕ} {f : Fin m × Bool → k → ℝ} {E : Matrix k k ℝ} {c : k → ℝ} {ρ : ℝ}

/-- Half as much again of the one for more of the other. -/
lemma young {Z : Matrix k k ℝ} (hZ : Z.PosSemidef) (x y : k → ℝ) {s : ℝ} (hs : 0 < s) : (x + y) ⬝ᵥ Z *ᵥ (x + y) ≤ (1 + s) * (x ⬝ᵥ Z *ᵥ x) + (1 + 1 / s) * (y ⬝ᵥ Z *ᵥ y) := by
  have h1 : 0 ≤ (s • x - y) ⬝ᵥ Z *ᵥ (s • x - y) := by simpa using hZ.dotProduct_mulVec_nonneg (s • x - y)
  have h2 : y ⬝ᵥ Z *ᵥ x = x ⬝ᵥ Z *ᵥ y := Moves.swap (by simpa [IsHermitian, conjTranspose_eq_transpose_of_trivial] using hZ.1) y x
  simp only [mulVec_sub, mulVec_add, mulVec_smul, sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, h2] at h1 ⊢
  have h3 : 0 ≤ 1 / s * (s * (s * (x ⬝ᵥ Z *ᵥ x)) - x ⬝ᵥ Z *ᵥ y * s - (s * (x ⬝ᵥ Z *ᵥ y) - y ⬝ᵥ Z *ᵥ y)) := mul_nonneg (by positivity) (by linarith)
  have h4 : 1 / s * (s * (s * (x ⬝ᵥ Z *ᵥ x)) - x ⬝ᵥ Z *ᵥ y * s - (s * (x ⬝ᵥ Z *ᵥ y) - y ⬝ᵥ Z *ᵥ y)) = s * (x ⬝ᵥ Z *ᵥ x) - 2 * (x ⬝ᵥ Z *ᵥ y) + 1 / s * (y ⬝ᵥ Z *ᵥ y) := by field_simp; ring
  linarith

/-- The kicks add their own spread. -/
lemma kicked (χ : Kicks k X) {Z : Matrix k k ℝ} (hZ : Zᵀ = Z) (y : k → ℝ) : ∑ x, χ.c x * ((y + χ.ε x) ⬝ᵥ Z *ᵥ (y + χ.ε x)) = y ⬝ᵥ Z *ᵥ y + (Z * χ.W).trace := by
  have e : ∀ x, χ.c x * ((y + χ.ε x) ⬝ᵥ Z *ᵥ (y + χ.ε x)) = χ.c x * (y ⬝ᵥ Z *ᵥ y) + 2 * ∑ i, (Z *ᵥ y) i * (χ.c x * χ.ε x i) + ∑ i, ∑ j, Z i j * (χ.c x * (χ.ε x j * χ.ε x i)) := fun x => by
    have h1 : ∑ i, (Z *ᵥ y) i * (χ.c x * χ.ε x i) = χ.c x * (χ.ε x ⬝ᵥ Z *ᵥ y) := by simp only [dotProduct, mul_sum]; exact sum_congr rfl fun i _ => by ring
    have h2 : ∑ i, ∑ j, Z i j * (χ.c x * (χ.ε x j * χ.ε x i)) = χ.c x * (χ.ε x ⬝ᵥ Z *ᵥ χ.ε x) := by
      simp only [dotProduct, mulVec, mul_sum]; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
    rw [h1, h2, mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, Moves.swap hZ y (χ.ε x)]; ring
  simp only [e, sum_add_distrib, ← sum_mul, χ.one, ← mul_sum]
  have h3 : ∑ x, ∑ i, (Z *ᵥ y) i * (χ.c x * χ.ε x i) = 0 := by
    rw [sum_comm]; exact sum_eq_zero fun i _ => by rw [← mul_sum, χ.mid, mul_zero]
  have h4 : ∑ x, ∑ i, ∑ j, Z i j * (χ.c x * (χ.ε x j * χ.ε x i)) = (Z * χ.W).trace := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Kicks.W, mul_sum]
    rw [sum_comm]; exact sum_congr rfl fun i _ => sum_comm
  rw [h3, h4]; ring

/-- **How a push is felt in the planes from then on.** `Z n` weighs the place with `n` acts to go. `calm`: under the best acts it fades by `θ`. `push`: strays are felt no more than `κ` times what they cost. `free`: `ω` is what the kicks bring to the planes, an act. -/
structure Felt (D : Moves k u) (χ : Kicks k X) (f : Fin m × Bool → k → ℝ) (Z : ℕ → Matrix k k ℝ) (θ κ ω : ℝ) : Prop where
  psd : ∀ n, (Z n).PosSemidef
  sees : ∀ n x, ∑ j, (f j ⬝ᵥ x) ^ 2 ≤ x ⬝ᵥ Z n *ᵥ x
  calm : ∀ n x, (D.left n *ᵥ x) ⬝ᵥ Z n *ᵥ (D.left n *ᵥ x) ≤ θ * (x ⬝ᵥ Z (n + 1) *ᵥ x)
  push : ∀ n e, (D.B *ᵥ e) ⬝ᵥ Z n *ᵥ (D.B *ᵥ e) ≤ κ * (e ⬝ᵥ D.M n *ᵥ e / 2)
  free : ∀ n, (Z n * χ.W).trace ≤ ω

/-- How far the best acts with `n` to come leave from `E v`, being there. 0 where `E v` is where they settle. -/
noncomputable def drift (D : Moves k u) (E : Matrix k k ℝ) (n : ℕ) (v : k → ℝ) : k → ℝ := D.left n *ᵥ (E *ᵥ v) + (D.B * aims D n) *ᵥ v - E *ᵥ v

variable {Z : ℕ → Matrix k k ℝ} {θ κ ω : ℝ}

/-- One act. -/
lemma strays_step (F : Felt D χ f Z θ κ ω) (h0 : 0 ≤ θ) (h1 : θ < 1) (n) (h : H) (a : u → ℝ) (v : k → ℝ) :
    ∑ x, χ.c x * ((lands D χ (b h) a x - E *ᵥ v) ⬝ᵥ Z n *ᵥ (lands D χ (b h) a x - E *ᵥ v)) ≤
      (1 + θ) / 2 * ((b h - E *ᵥ v) ⬝ᵥ Z (n + 1) *ᵥ (b h - E *ᵥ v)) + (6 / (1 - θ) * (κ * loss D b v n h a + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) + ω) := by
  have ht : 0 < 1 - θ := by linarith
  set e := a - D.best n (b h) v with he
  set y := D.B *ᵥ e + drift D E n v with hy
  have h2 : ∀ x, lands D χ (b h) a x - E *ᵥ v = (D.left n *ᵥ (b h - E *ᵥ v) + y) + χ.ε x := fun x => by
    have g := D.goes n (b h) v
    have e1 : D.B *ᵥ a = D.B *ᵥ e + D.B *ᵥ D.best n (b h) v := by rw [← mulVec_add, he, sub_add_cancel]
    have e2 : D.A *ᵥ b h + D.B *ᵥ a = D.B *ᵥ e + (D.left n *ᵥ b h + (D.B * aims D n) *ᵥ v) := by
      rw [e1, aims, ← Matrix.mul_assoc, ← g]; abel
    rw [lands, e2, hy, drift, mulVec_sub (D.left n)]; abel
  simp only [h2]
  have sZ : (Z n)ᵀ = Z n := by simpa [IsHermitian, conjTranspose_eq_transpose_of_trivial] using (F.psd n).1
  rw [kicked χ sZ]
  have a1 := young (F.psd n) (D.left n *ᵥ (b h - E *ᵥ v)) y (s := (1 - θ) / 2) (by linarith)
  have a2 := young (F.psd n) (D.B *ᵥ e) (drift D E n v) one_pos
  have a3 := F.calm n (b h - E *ᵥ v)
  have a4 := F.push n e
  have a5 := F.free n
  have nn : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have nn' : 0 ≤ (b h - E *ᵥ v) ⬝ᵥ Z (n + 1) *ᵥ (b h - E *ᵥ v) := by simpa using (F.psd (n + 1)).dotProduct_mulVec_nonneg (b h - E *ᵥ v)
  have b1 : (1 + (1 - θ) / 2) * ((D.left n *ᵥ (b h - E *ᵥ v)) ⬝ᵥ Z n *ᵥ (D.left n *ᵥ (b h - E *ᵥ v))) ≤ (1 + θ) / 2 * ((b h - E *ᵥ v) ⬝ᵥ Z (n + 1) *ᵥ (b h - E *ᵥ v)) := by
    refine (mul_le_mul_of_nonneg_left a3 (by linarith)).trans ?_
    rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (1 - θ)]) nn'
  have b2 : (1 + 1 / ((1 - θ) / 2)) * (y ⬝ᵥ Z n *ᵥ y) ≤ 6 / (1 - θ) * (κ * loss D b v n h a + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) := by
    have c1 : 1 + 1 / ((1 - θ) / 2) ≤ 3 / (1 - θ) := by rw [show 1 + 1 / ((1 - θ) / 2) = (3 - θ) / (1 - θ) by field_simp; ring]; gcongr; linarith
    refine (mul_le_mul_of_nonneg_right c1 (nn y)).trans ?_
    have c2 : y ⬝ᵥ Z n *ᵥ y ≤ 2 * (κ * loss D b v n h a + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) := by
      change _ ≤ 2 * (κ * (e ⬝ᵥ D.M n *ᵥ e / 2) + _); rw [hy]; linarith
    refine (mul_le_mul_of_nonneg_left c2 (by positivity)).trans (le_of_eq ?_); ring
  linarith

/-- **Strays, all told.** How far from the best place an agent lands in the planes, over a life, is no more than its strays cost, what the kicks bring, where it began, and how the best acts themselves leave from there. -/
lemma strays (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (F : Felt D χ f Z θ κ ω) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 ≤ κ) (hω : 0 ≤ ω) (hM : ∀ n, (D.M n).PosDef) (σ : ℕ → H → u → ℝ) (v : k → ℝ) (r : ℕ) : ∀ n h,
    toll (life D χ G b nx v) σ (ere r fun n h => strange D χ b E f v h (σ n h)) n h ≤
      2 / (1 - θ) * ((1 + θ) / 2 * ((b h - E *ᵥ v) ⬝ᵥ Z n *ᵥ (b h - E *ᵥ v)) + toll (life D χ G b nx v) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss D b v n h (σ n h) + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) + ω) n h) := by
  have ht : 0 < 1 - θ := by linarith
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have ln : ∀ n h, 0 ≤ loss D b v n h (σ n h) := fun n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) v)) zero_le_two
  have bn : ∀ n h, 0 ≤ 6 / (1 - θ) * (κ * loss D b v n h (σ n h) + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) + ω := fun n h => by have := ln n h; have := nn n (drift D E n v); positivity
  intro n
  induction n with
  | zero => intro h; simp only [toll, add_zero]; have := nn 0 (b h - E *ᵥ v); positivity
  | succ n ih =>
    intro h
    by_cases hr : r < n
    swap
    · -- nothing of it counts yet
      have z : ∀ e : ℕ → H → ℝ, ∀ n' ≤ n + 1, ∀ h, toll (life D χ G b nx v) σ (ere r e) n' h = 0 := fun e n' => by
        induction n' with
        | zero => exact fun _ _ => rfl
        | succ n' ih' => intro hn h; rw [toll]; simp only [ih' (by omega)]; rw [ere, ite_eq_right (by omega)]; simp
      rw [z _ _ le_rfl, z _ _ le_rfl]; have := nn (n + 1) (b h - E *ᵥ v); positivity
    · set a := σ n h with ha
      set S := ∑ x, χ.c x * ((lands D χ (b h) a x - E *ᵥ v) ⬝ᵥ Z n *ᵥ (lands D χ (b h) a x - E *ᵥ v)) with hS
      have e1 : ∀ e : ℕ → H → ℝ, ere r e n h = e n h := fun e => ite_eq_left hr
      have s1 : strange D χ b E f v h a ≤ S := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (F.sees n _) (χ.nn x)
      have s2 := strays_step (E := E) (b := b) F h0 h1 n h a v
      rw [← hS] at s2
      set R := ∑ o, (life D χ G b nx v).p h a o * toll (life D χ G b nx v) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss D b v n h (σ n h) + drift D E n v ⬝ᵥ Z n *ᵥ drift D E n v) + ω) n (nx h a o) with hR
      have s3 : ∑ o, (life D χ G b nx v).p h a o * toll (life D χ G b nx v) σ (ere r fun n h => strange D χ b E f v h (σ n h)) n (nx h a o) ≤ 2 / (1 - θ) * ((1 + θ) / 2 * S + R) := by
        refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih (nx h a o)) ((life D χ G b nx v).nn h a o)).trans (le_of_eq ?_)
        have e2 := mean_kick (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (v := v) h a (fun x => (lands D χ (b h) a x - E *ᵥ v) ⬝ᵥ Z n *ᵥ (lands D χ (b h) a x - E *ᵥ v))
        rw [← hS] at e2
        rw [← e2, hR]; simp only [hb, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
      rw [toll, toll, e1, e1]
      change strange D χ b E f v h a + ∑ o, (life D χ G b nx v).p h a o * toll (life D χ G b nx v) σ _ n (nx h a o) ≤ 2 / (1 - θ) * (_ + (_ + R))
      have e3 : S + 2 / (1 - θ) * ((1 + θ) / 2 * S + R) = 2 / (1 - θ) * (S + R) := by field_simp; ring
      have s4 := mul_le_mul_of_nonneg_left s2 (by positivity : 0 ≤ 2 / (1 - θ))
      linarith

/-- **The floor for any body, any agent**, on worlds that are worth the same. `Λ` is the agent's own loss. Three things have told: strays, which are paid for (`Λ`); the kicks (`ω j`), free; the way there (`d₀`, `T`), once. That going to the best place itself tells isn't among them. -/
theorem level_floor (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hM : ∀ n, (D.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes E f c)
    {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks D f q γ) (F : Felt D χ f Z θ κ ω) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 ≤ κ) (hω : 0 ≤ ω) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) {d₀ T : ℝ}
    (hd : ∀ t, (b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t) ≤ d₀) (hT : ∀ t, ∑ n ∈ range N, drift D E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D E n (world f c ρ t) ≤ T) :
    ∑ j ∈ range N, 3 / 32 * γ * (m * Y) ^ 2 / (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ)) + 12 * κ / (1 - θ) ^ 2 * lost D χ G b nx f c ρ σ N h₀ + 2 / (1 - θ) * ω * j) ≤ lost D χ G b nx f c ρ σ N h₀ := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have ht : 0 < 1 - θ := by linarith
  have hV := world_cont (f := f) (c := c) (ρ := ρ)
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have ln : ∀ t n (h : H), 0 ≤ loss D b (world f c ρ t) n h (σ n h) := fun t n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) (world f c ρ t))) zero_le_two
  have cL : Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ := toll_cont hV σ (e := fun t n h => loss D b (world f c ρ t) n h (σ n h)) (fun _ _ => loss_cont _ _ _) _ h₀
  set Λ := lost D χ G b nx f c ρ σ N h₀ with hΛ
  have Λ0 : 0 ≤ Λ := integral_nonneg fun t => toll_nn (ln t) _ _
  have d0 : 0 ≤ d₀ := (nn _ _).trans (hd 1)
  have T0 : 0 ≤ T := (sum_nonneg fun n _ => nn n _).trans (hT 1)
  have seen : ∀ r, shown D χ G b nx E f c ρ σ N r h₀ ≤ 2 / (1 - θ) * (d₀ + 6 / (1 - θ) * (κ * Λ + T) + (N - (r + 1) : ℕ) * ω) := fun r => by
    have cS : Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => strange D χ b E f (world f c ρ t) h (σ n h)) N h₀ := toll_cont hV σ (e := fun t => ere r fun n h => strange D χ b E f (world f c ρ t) h (σ n h)) (ere_cont r fun _ _ => strange_cont _ _) _ h₀
    have e : 2 / (1 - θ) * (d₀ + 6 / (1 - θ) * (κ * Λ + T) + (N - (r + 1) : ℕ) * ω) = ∫ t, (2 / (1 - θ) * (6 / (1 - θ) * κ) * toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ + 2 / (1 - θ) * (d₀ + 6 / (1 - θ) * T + (N - (r + 1) : ℕ) * ω)) ∂even m := by
      rw [integral_add (f := fun t => 2 / (1 - θ) * (6 / (1 - θ) * κ) * toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀) (fine (continuous_const.mul cL)) (integrable_const _), integral_const_mul]
      simp only [integral_const, probReal_univ, one_smul]; rw [hΛ, lost]; ring
    rw [e]
    refine integral_mono (fine cS) (fine ((continuous_const.mul cL).add continuous_const)) fun t => ?_
    refine (strays hb F h0 h1 hκ hω hM σ (world f c ρ t) r N h₀).trans ?_
    have a1 : (1 + θ) / 2 * ((b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t)) ≤ d₀ :=
      (mul_le_mul_of_nonneg_right (by linarith : (1 + θ) / 2 ≤ 1) (nn _ _)).trans (by rw [one_mul]; exact hd t)
    have a2 : toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss D b (world f c ρ t) n h (σ n h) + drift D E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D E n (world f c ρ t)) + ω) N h₀ ≤
        6 / (1 - θ) * (κ * toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ + T) + (N - (r + 1) : ℕ) * ω := by
      have e1 := toll_ere (life D χ G b nx (world f c ρ t)) σ r ω N h₀
      have e2 : ∀ (g : ℕ → ℝ) n h, toll (life D χ G b nx (world f c ρ t)) σ (fun n _ => g n) n h = ∑ i ∈ range n, g i := fun g n => by
        induction n with
        | zero => intro h; simp [toll]
        | succ n ih => intro h; rw [toll, sum_range_succ]; simp only [ih]; rw [← sum_mul, (life D χ G b nx (world f c ρ t)).one]; ring
      have e3 := e2 (fun n => drift D E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D E n (world f c ρ t)) N h₀
      refine le_trans ?_ (add_le_add_left (mul_le_mul_of_nonneg_left (add_le_add_right (hT t) _) (by positivity : 0 ≤ 6 / (1 - θ))) _)
      rw [← e1, ← e3, ← toll_mul, ← toll_add, ← toll_mul, ← toll_add]
      refine toll_mono (fun n h => ?_) _ _
      have := ln t n h; have := nn n (drift D E n (world f c ρ t))
      unfold ere; split_ifs
      · exact le_rfl
      · positivity
    have a3 := mul_le_mul_of_nonneg_left (add_le_add a1 a2) (by positivity : 0 ≤ 2 / (1 - θ))
    refine a3.trans (le_of_eq ?_); ring
  have c1 : ∀ r, Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ := fun r => toll_cont hV σ (e := fun t => only r fun n h => loss D b (world f c ρ t) n h (σ n h)) (just_cont r fun _ _ => loss_cont _ _ _) _ h₀
  have all : ∑ r ∈ range N, ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ ∂even m = Λ := by
    rw [← integral_finsetSum _ fun r _ => fine (c1 r)]; simp only [toll_acts]; rfl
  refine le_trans ?_ all.le
  rw [← sum_range_reflect fun r => ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss D b (world f c ρ t) n h (σ n h)) N h₀ ∂even m]
  refine sum_le_sum fun j hj => ?_
  have hjN := mem_range.1 hj
  have h2 := level_act (D := D) (χ := χ) (G := G) (b := b) (nx := nx) hm hY hG hρ P hγ A σ (N - 1 - j) j h₀
  rw [show N - 1 - j + 1 + j = N by omega] at h2
  refine le_trans ?_ h2
  have h3 := seen (N - 1 - j)
  rw [show N - (N - 1 - j + 1) = j by omega] at h3
  have s0 : 0 ≤ shown D χ G b nx E f c ρ σ N (N - 1 - j) h₀ := integral_nonneg fun t => toll_nn (ere_nn fun _ _ => strange_nn _ _ _) _ _
  refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
  refine (add_le_add_right h3 _).trans (le_of_eq ?_)
  field_simp; ring

/-- **Where no kick reaches the planes the root stays**, however well going to the best place seems to tell of `v`. -/
theorem level_root (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hM : ∀ n, (D.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes E f c)
    {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks D f q γ) (F : Felt D χ f Z θ κ 0) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 < κ) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) {d₀ T : ℝ}
    (hd : ∀ t, (b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t) ≤ d₀) (hT : ∀ t, ∑ n ∈ range N, drift D E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D E n (world f c ρ t) ≤ T)
    (long : 2 * (1 - θ) ^ 2 * (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ))) ^ 2 ≤ 9 / 8 * κ * γ * (m * Y) ^ 2 * N) :
    (1 - θ) * (m * Y) * √(γ * N / (256 * κ)) ≤ lost D χ G b nx f c ρ σ N h₀ := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have ht : 0 < 1 - θ := by linarith
  have h2 := level_floor hm hY hG hρ hM hb P hγ A F h0 h1 hκ.le le_rfl σ N h₀ hd hT
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have ln : ∀ t n (h : H), 0 ≤ loss D b (world f c ρ t) n h (σ n h) := fun t n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) (world f c ρ t))) zero_le_two
  set Λ := lost D χ G b nx f c ρ σ N h₀ with hΛ
  have Λ0 : 0 ≤ Λ := integral_nonneg fun t => toll_nn (ln t) _ _
  have d0 : 0 ≤ d₀ := (nn _ _).trans (hd 1)
  have T0 : 0 ≤ T := (sum_nonneg fun n _ => nn n _).trans (hT 1)
  set K := 3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ)) with hK
  have K0 : 0 < K := by positivity
  simp only [mul_zero, zero_mul, add_zero, sum_const, card_range, nsmul_eq_mul] at h2
  rw [mul_div_assoc', div_le_iff₀ (by positivity)] at h2
  by_contra h3
  have h3 := not_le.1 h3
  set R := (1 - θ) * (m * Y) * √(γ * N / (256 * κ)) with hR
  have R2 : R ^ 2 = (1 - θ) ^ 2 * (m * Y) ^ 2 * (γ * N / (256 * κ)) := by rw [hR, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
  have R0 : 0 < R := lt_of_le_of_lt Λ0 h3
  have e1 : 12 * κ / (1 - θ) ^ 2 * R ^ 2 = 3 / 64 * γ * (m * Y) ^ 2 * N := by rw [R2]; field_simp; ring
  -- `K R` is no more either
  have e2 : (K * R) ^ 2 ≤ (3 / 64 * γ * (m * Y) ^ 2 * N) ^ 2 := by
    rw [mul_pow, R2]
    have h4 := mul_le_mul_of_nonneg_right long (by positivity : 0 ≤ (m * Y) ^ 2 * (γ * N / (512 * κ)))
    refine le_trans (le_of_eq ?_) (h4.trans (le_of_eq ?_))
    · field_simp; ring
    · field_simp; ring
  have e3 := abs_le_of_sq_le_sq e2 (by positivity)
  have e4 := (abs_le.1 e3).2
  have e5 : Λ * K < R * K := mul_lt_mul_of_pos_right h3 K0
  have e6 : 12 * κ / (1 - θ) ^ 2 * Λ ^ 2 ≤ 12 * κ / (1 - θ) ^ 2 * R ^ 2 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ Λ0 h3.le 2) (by positivity)
  linarith
end Paid

/-! ### What the kicks reach -/

section Reach
variable {k u X : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X] {D : Moves k u} {χ : Kicks k X} {m : ℕ} {f : Fin m × Bool → k → ℝ} {θ κ : ℝ}

/-- The planes' own weight. -/
def plane (f : Fin m × Bool → k → ℝ) : Matrix k k ℝ := ∑ j, vecMulVec (f j) (f j)

lemma plane_mul (f : Fin m × Bool → k → ℝ) (x : k → ℝ) : plane f *ᵥ x = ∑ j, (f j ⬝ᵥ x) • f j := by
  rw [plane, sum_mulVec]; refine sum_congr rfl fun j _ => ?_
  rw [vecMulVec_mulVec]; simp [dotProduct_comm]
lemma plane_quad (f : Fin m × Bool → k → ℝ) (x : k → ℝ) : x ⬝ᵥ plane f *ᵥ x = ∑ j, (f j ⬝ᵥ x) ^ 2 := by
  rw [plane_mul, dotProduct_sum]; exact sum_congr rfl fun j _ => by rw [dotProduct_smul, smul_eq_mul, dotProduct_comm x, sq]
lemma plane_psd (f : Fin m × Bool → k → ℝ) : (plane f).PosSemidef := posSemidef_sum _ fun j _ => by simpa using posSemidef_vecMulVec_self_star (f j)

/-- **How a push is felt**, by the backward recursion: now, and as the best acts carry it on. -/
noncomputable def feel (D : Moves k u) (f : Fin m × Bool → k → ℝ) (θ : ℝ) : ℕ → Matrix k k ℝ
  | 0 => plane f
  | n + 1 => plane f + θ⁻¹ • ((D.left n)ᵀ * feel D f θ n * D.left n)

lemma feel_quad (n) (x : k → ℝ) : x ⬝ᵥ feel D f θ (n + 1) *ᵥ x = ∑ j, (f j ⬝ᵥ x) ^ 2 + θ⁻¹ * ((D.left n *ᵥ x) ⬝ᵥ feel D f θ n *ᵥ (D.left n *ᵥ x)) := by
  rw [feel, add_mulVec, dotProduct_add, plane_quad, smul_mulVec, dotProduct_smul, smul_eq_mul, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x, vecMul_transpose]

lemma feel_psd (h : 0 < θ) : ∀ n, (feel D f θ n).PosSemidef
  | 0 => plane_psd f
  | n + 1 => (plane_psd f).add (PosSemidef.smul (by simpa [conjTranspose_eq_transpose_of_trivial] using (feel_psd h n).conjTranspose_mul_mul_same (D.left n)) (by positivity))

/-- **A part of the directions that is dead**: it holds the planes, the best acts carry nothing into it from outside, no kick reaches it. -/
structure Dead (D : Moves k u) (χ : Kicks k X) (f : Fin m × Bool → k → ℝ) (V : Submodule ℝ (k → ℝ)) : Prop where
  holds : ∀ j, f j ∈ V
  shut : ∀ n, ∀ x ∈ V, (D.left n)ᵀ *ᵥ x ∈ V
  still : ∀ x ∈ V, χ.W *ᵥ x = 0

lemma Dead.feel_in {V : Submodule ℝ (k → ℝ)} (Δ : Dead D χ f V) : ∀ n x, feel D f θ n *ᵥ x ∈ V
  | 0, x => by rw [feel, plane_mul]; exact V.sum_mem fun j _ => V.smul_mem _ (Δ.holds j)
  | n + 1, x => by
    rw [feel, add_mulVec, plane_mul, smul_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]
    exact V.add_mem (V.sum_mem fun j _ => V.smul_mem _ (Δ.holds j)) (V.smul_mem _ (Δ.shut n _ (Δ.feel_in n _)))

/-- **No kick is felt in a dead part**, now or later. -/
lemma Dead.free {V : Submodule ℝ (k → ℝ)} (Δ : Dead D χ f V) (n) : (feel D f θ n * χ.W).trace = 0 := by
  have : χ.W * feel D f θ n = 0 := by
    refine Matrix.ext_of_mulVec_single fun j => ?_
    rw [← mulVec_mulVec, Δ.still _ (Δ.feel_in n _), zero_mulVec]
  rw [trace_mul_comm, this, trace_zero]

/-- So all `Felt` asks for but one is had for nothing; that one is that pushes die out (`push`). -/
theorem Dead.felt {V : Submodule ℝ (k → ℝ)} (Δ : Dead D χ f V) (h : 0 < θ) (push : ∀ n e, (D.B *ᵥ e) ⬝ᵥ feel D f θ n *ᵥ (D.B *ᵥ e) ≤ κ * (e ⬝ᵥ D.M n *ᵥ e / 2)) : Felt D χ f (feel D f θ) θ κ 0 where
  psd := feel_psd h
  sees n x := by
    cases n with
    | zero => rw [feel, plane_quad]
    | succ n =>
      rw [feel_quad]
      have : 0 ≤ (D.left n *ᵥ x) ⬝ᵥ feel D f θ n *ᵥ (D.left n *ᵥ x) := by simpa using (feel_psd (D := D) (f := f) h n).dotProduct_mulVec_nonneg (D.left n *ᵥ x)
      exact le_add_of_nonneg_right (by positivity)
  calm n x := by
    rw [feel_quad, mul_add, ← mul_assoc, mul_inv_cancel₀ h.ne', one_mul]
    exact le_add_of_nonneg_left (mul_nonneg h.le (sum_nonneg fun _ _ => sq_nonneg _))
  push := push
  free n := (Δ.free n).le

/-- **The rank condition**, where the best acts are always the same, `L` being where they lead (`BamdpLinearBody.Moves.left`): `w` is dead to the kicks for ever if it is for the first `d` acts. It is controllability of `(L, W)`: the kicks reach all but the `w` with `W Lᵀⁱ w = 0`, `i < d`. -/
theorem reach (L W : Matrix k k ℝ) (w : k → ℝ) (h : ∀ i < Fintype.card k, W *ᵥ (Lᵀ ^ i *ᵥ w) = 0) (i : ℕ) : W *ᵥ (Lᵀ ^ i *ᵥ w) = 0 := by
  rw [Matrix.pow_eq_aeval_mod_charpoly]
  set p := Polynomial.X ^ i %ₘ Lᵀ.charpoly with hp
  rcases isEmpty_or_nonempty k with he | he
  · exact Subsingleton.elim _ _
  have hd : p.natDegree < Fintype.card k := by
    have h1 := Polynomial.natDegree_modByMonic_lt (Polynomial.X ^ i : Polynomial ℝ) (Matrix.charpoly_monic Lᵀ) (fun h1 => by
      have h2 := Matrix.charpoly_natDegree_eq_dim Lᵀ
      rw [h1, Polynomial.natDegree_one] at h2; exact Fintype.card_ne_zero h2.symm)
    rwa [Matrix.charpoly_natDegree_eq_dim] at h1
  rw [Polynomial.aeval_eq_sum_range, sum_mulVec, mulVec_sum]
  refine sum_eq_zero fun j hj => ?_
  rw [smul_mulVec, mulVec_smul, h j (by have := mem_range.1 hj; omega), smul_zero]

/-- The directions no kick reaches, now or later. -/
def quietPart (L W : Matrix k k ℝ) : Submodule ℝ (k → ℝ) where
  carrier := {w | ∀ i, W *ᵥ (Lᵀ ^ i *ᵥ w) = 0}
  zero_mem' i := by simp
  add_mem' h h' i := by rw [mulVec_add, mulVec_add, h i, h' i, add_zero]
  smul_mem' c w h i := by rw [mulVec_smul, mulVec_smul, h i, smul_zero]

/-- It is dead. -/
theorem quiet_dead {L : Matrix k k ℝ} (hL : ∀ n, D.left n = L) (hf : ∀ j, ∀ i < Fintype.card k, χ.W *ᵥ (Lᵀ ^ i *ᵥ f j) = 0) : Dead D χ f (quietPart L χ.W) where
  holds j := reach L χ.W (f j) (hf j)
  shut n x hx i := by
    have h : Lᵀ ^ i *ᵥ (Lᵀ *ᵥ x) = Lᵀ ^ (i + 1) *ᵥ x := by rw [mulVec_mulVec, ← pow_succ]
    rw [hL, h]; exact hx (i + 1)
  still x hx := by have := hx 0; rwa [pow_zero, one_mulVec] at this
end Reach

/-! ### Why it is so: the best place is the slope of its worth -/

section Slope
variable {k u : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u]

/-- **Where a body settles hangs on `v` by a symmetric matrix**, for all `A`, `B`, `Q`, `R`. `E v` is a place that can be kept, by `U v`, and no other that can be kept is better (`best`, to first order). -/
theorem settled_symm (D : Moves k u) {E : Matrix k k ℝ} {U : Matrix u k ℝ} (keeps : E = D.A * E + D.B * U)
    (best : ∀ (v z : k → ℝ) (a : u → ℝ), z = D.A *ᵥ z + D.B *ᵥ a → z ⬝ᵥ v = z ⬝ᵥ D.Q *ᵥ (E *ᵥ v) + a ⬝ᵥ D.R *ᵥ (U *ᵥ v)) : Eᵀ = E := by
  have h : ∀ v w : k → ℝ, (E *ᵥ w) ⬝ᵥ v = (E *ᵥ w) ⬝ᵥ D.Q *ᵥ (E *ᵥ v) + (U *ᵥ w) ⬝ᵥ D.R *ᵥ (U *ᵥ v) := fun v w =>
    best v (E *ᵥ w) (U *ᵥ w) (by conv_lhs => rw [keeps, add_mulVec, ← mulVec_mulVec, ← mulVec_mulVec])
  have s : ∀ v w : k → ℝ, (E *ᵥ w) ⬝ᵥ v = (E *ᵥ v) ⬝ᵥ w := fun v w => by
    rw [h v w, h w v, Moves.swap D.hQ (E *ᵥ w), Moves.swap D.hR (U *ᵥ w)]
  ext i j
  have := s (Pi.single j 1) (Pi.single i 1)
  simpa [mulVec_single] using this

/-- What a kept place is worth an act is `v · E v / 2`, so in the worlds of `Planes` it is alike, and its slope in `v` is the place itself. -/
theorem settled_worth (D : Moves k u) {E : Matrix k k ℝ} {U : Matrix u k ℝ} (keeps : E = D.A * E + D.B * U)
    (best : ∀ (v z : k → ℝ) (a : u → ℝ), z = D.A *ᵥ z + D.B *ᵥ a → z ⬝ᵥ v = z ⬝ᵥ D.Q *ᵥ (E *ᵥ v) + a ⬝ᵥ D.R *ᵥ (U *ᵥ v)) (v : k → ℝ) : D.pays v (U *ᵥ v) (E *ᵥ v) = v ⬝ᵥ E *ᵥ v / 2 := by
  have := best v (E *ᵥ v) (U *ᵥ v) (by conv_lhs => rw [keeps, add_mulVec, ← mulVec_mulVec, ← mulVec_mulVec])
  rw [Moves.pays, dotProduct_comm v]; linarith

/-- The settled Riccati equation gives such a place: `S`, `K` solve it, `M = R + Bᵀ S B`. -/
theorem settled_best (D : Moves k u) {P K : Matrix k k ℝ} (hM : IsUnit (D.R + D.Bᵀ * (D.Q + P) * D.B).det)
    (eP : P = D.Aᵀ * (D.Q + P) * D.A - D.Aᵀ * (D.Q + P) * D.B * (D.R + D.Bᵀ * (D.Q + P) * D.B)⁻¹ * (D.Bᵀ * (D.Q + P) * D.A))
    (eK : K = D.Aᵀ * (1 + K) - D.Aᵀ * (D.Q + P) * D.B * (D.R + D.Bᵀ * (D.Q + P) * D.B)⁻¹ * (D.Bᵀ * (1 + K)))
    {E : Matrix k k ℝ} (keeps : E = D.A * E + D.B * ((D.R + D.Bᵀ * (D.Q + P) * D.B)⁻¹ * (D.Bᵀ * (1 + K) - D.Bᵀ * (D.Q + P) * D.A * E))) (v z : k → ℝ) (a : u → ℝ) (hz : z = D.A *ᵥ z + D.B *ᵥ a) :
    z ⬝ᵥ v = z ⬝ᵥ D.Q *ᵥ (E *ᵥ v) + a ⬝ᵥ D.R *ᵥ (((D.R + D.Bᵀ * (D.Q + P) * D.B)⁻¹ * (D.Bᵀ * (1 + K) - D.Bᵀ * (D.Q + P) * D.A * E)) *ᵥ v) := by
  set M := D.R + D.Bᵀ * (D.Q + P) * D.B with hMd
  set S := D.Q + P with hS
  set U := M⁻¹ * (D.Bᵀ * (1 + K) - D.Bᵀ * S * D.A * E) with hU
  -- the price of the place
  set l := (1 + K) - S * E with hl
  have r1 : D.R * U = D.Bᵀ * l := by
    have h1 : M * U = D.Bᵀ * (1 + K) - D.Bᵀ * S * D.A * E := by rw [hU, ← Matrix.mul_assoc, mul_nonsing_inv _ hM, Matrix.one_mul]
    have h2 : D.R * U = M * U - D.Bᵀ * S * (D.B * U) := by rw [hMd, Matrix.add_mul]; simp only [Matrix.mul_assoc]; abel
    have h3 : D.B * U = E - D.A * E := by rw [eq_sub_iff_add_eq, add_comm]; exact keeps.symm
    rw [h2, h1, h3, hl]; simp only [Matrix.mul_sub, Matrix.mul_assoc]; abel
  have r2 : D.Aᵀ * l = K - P * E := by
    have h3 : D.B * U = E - D.A * E := by rw [eq_sub_iff_add_eq, add_comm]; exact keeps.symm
    have h4 : D.Aᵀ * S * (D.B * U) = D.Aᵀ * S * D.B * M⁻¹ * (D.Bᵀ * (1 + K)) - D.Aᵀ * S * D.B * M⁻¹ * (D.Bᵀ * S * D.A) * E := by
      rw [hU]; simp only [Matrix.mul_sub, Matrix.mul_assoc]
    have h5 : K - P * E = D.Aᵀ * (1 + K) - D.Aᵀ * S * D.A * E - (D.Aᵀ * S * D.B * M⁻¹ * (D.Bᵀ * (1 + K)) - D.Aᵀ * S * D.B * M⁻¹ * (D.Bᵀ * S * D.A) * E) := by
      conv_lhs => rw [eK, eP]
      rw [Matrix.sub_mul]; abel
    rw [h5, ← h4, h3, hl]; simp only [Matrix.mul_sub, Matrix.mul_assoc]; abel
  have r3 : l - D.Aᵀ * l = 1 - D.Q * E := by rw [r2, hl, hS, Matrix.add_mul]; abel
  have e1 : a ⬝ᵥ D.R *ᵥ (U *ᵥ v) = (z - D.A *ᵥ z) ⬝ᵥ l *ᵥ v := by
    have : z - D.A *ᵥ z = D.B *ᵥ a := by rw [sub_eq_iff_eq_add, add_comm]; exact hz
    rw [mulVec_mulVec, r1, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, this]
  have e2 : (z - D.A *ᵥ z) ⬝ᵥ l *ᵥ v = z ⬝ᵥ (l - D.Aᵀ * l) *ᵥ v := by
    rw [sub_dotProduct, sub_mulVec l, dotProduct_sub, ← mulVec_mulVec v D.Aᵀ l, dotProduct_mulVec z D.Aᵀ, vecMul_transpose]
  rw [e1, e2, r3, sub_mulVec, one_mulVec, dotProduct_sub, mulVec_mulVec]; ring
end Slope

/-! ### A prior, and a size of the pay, that will do -/

section Box
open MeasureTheory
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X] {ℓ : ℝ}

/-- A tent over `[-ℓ, ℓ]`; its square is a density. -/
noncomputable def tent (ℓ x : ℝ) : ℝ := √(3 / (2 * ℓ ^ 3)) * max 0 (ℓ - |x|)

lemma tent_nn (ℓ x : ℝ) : 0 ≤ tent ℓ x := mul_nonneg (Real.sqrt_nonneg _) (le_max_left _ _)
lemma tent_cont (ℓ : ℝ) : Continuous (tent ℓ) := by unfold tent; fun_prop
lemma tent_out {x : ℝ} (h : ℓ ≤ |x|) : tent ℓ x = 0 := by rw [tent, max_eq_left (by linarith), mul_zero]
lemma tent_ends (ℓ : ℝ) : HasCompactSupport (tent ℓ) := HasCompactSupport.intro (isCompact_Icc (a := -ℓ) (b := ℓ)) fun x hx => tent_out (by
  by_contra h
  have := abs_le.1 (not_le.1 h).le
  exact hx ⟨this.1, this.2⟩)
lemma tent_one (h : 0 < ℓ) : ∫ x, tent ℓ x ^ 2 = 1 := by
  have e : ∀ x, tent ℓ x ^ 2 = 3 / (2 * ℓ ^ 3) * (fun y => max 0 (ℓ - y) ^ 2) |x| := fun x => by rw [tent, mul_pow, Real.sq_sqrt (by positivity)]
  simp only [e]
  rw [integral_const_mul, integral_comp_abs (f := fun y => max 0 (ℓ - y) ^ 2)]
  have e2 : ∫ x in Set.Ioi 0, max 0 (ℓ - x) ^ 2 = ∫ x in (0 : ℝ)..ℓ, (ℓ - x) ^ 2 := by
    rw [intervalIntegral.integral_of_le h.le]
    rw [setIntegral_eq_of_subset_of_forall_sdiff_eq_zero (t := Set.Ioi (0 : ℝ)) (s := Set.Ioc 0 ℓ) (f := fun x => max 0 (ℓ - x) ^ 2) measurableSet_Ioi (fun x hx => hx.1) fun x hx => ?_]
    · refine setIntegral_congr_fun measurableSet_Ioc fun x hx => ?_
      rw [max_eq_right (by linarith [hx.2])]
    · have : ℓ < x := by by_contra h2; exact hx.2 ⟨hx.1, not_lt.1 h2⟩
      rw [max_eq_left (by linarith)]; simp
  rw [e2, intervalIntegral.integral_comp_sub_left (fun x => x ^ 2) ℓ, integral_pow]
  simp; field_simp; norm_num

lemma tent_near (h : 0 < ℓ) (x y : ℝ) : (tent ℓ x - tent ℓ y) ^ 2 ≤ 3 / (2 * ℓ ^ 3) * (x - y) ^ 2 := by
  rw [tent, tent, ← mul_sub, mul_pow, Real.sq_sqrt (by positivity)]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  refine sq_le_sq.2 ((abs_max_sub_max_le_max _ _ _ _).trans ?_)
  rw [sub_self, abs_zero, max_eq_right (abs_nonneg _), sub_sub_sub_cancel_left, abs_sub_comm x y]
  exact abs_abs_sub_abs_le _ _

/-- How much it has in common with itself moved by `y`. -/
noncomputable def meet (ℓ y : ℝ) : ℝ := ∫ x, tent ℓ x * tent ℓ (x + y)

lemma meet_int (ℓ y : ℝ) : Integrable fun x => tent ℓ x * tent ℓ (x + y) :=
  ((tent_cont ℓ).mul ((tent_cont ℓ).comp (continuous_id.add continuous_const))).integrable_of_hasCompactSupport (tent_ends ℓ).mul_right
lemma tent_sq_int (ℓ : ℝ) : Integrable fun x => tent ℓ x ^ 2 :=
  (((tent_cont ℓ).mul (tent_cont ℓ)).integrable_of_hasCompactSupport (tent_ends ℓ).mul_right).congr (.of_forall fun x => (sq (tent ℓ x)).symm)

lemma meet_nn (ℓ y : ℝ) : 0 ≤ meet ℓ y := integral_nonneg fun _ => mul_nonneg (tent_nn _ _) (tent_nn _ _)

lemma meet_is (h : 0 < ℓ) (y : ℝ) : meet ℓ y = 1 - (∫ x, (tent ℓ x - tent ℓ (x + y)) ^ 2) / 2 := by
  have i1 := tent_sq_int ℓ
  have i2 : Integrable fun x => tent ℓ (x + y) ^ 2 := i1.comp_add_right y
  have e : ∀ x, (tent ℓ x - tent ℓ (x + y)) ^ 2 = (tent ℓ x ^ 2 + tent ℓ (x + y) ^ 2) - 2 * (tent ℓ x * tent ℓ (x + y)) := fun x => by ring
  have h1 : ∫ x, (tent ℓ x - tent ℓ (x + y)) ^ 2 = (∫ x, (tent ℓ x ^ 2 + tent ℓ (x + y) ^ 2)) - ∫ x, 2 * (tent ℓ x * tent ℓ (x + y)) :=
    (integral_congr_ae (.of_forall e)).trans (integral_sub (i1.add i2) ((meet_int ℓ y).const_mul 2))
  have h2 : ∫ x, (tent ℓ x ^ 2 + tent ℓ (x + y) ^ 2) = 1 + 1 := by
    rw [integral_add i1 i2, tent_one h]; congr 1
    exact (integral_add_right_eq_self (fun x => tent ℓ x ^ 2) y).trans (tent_one h)
  have h3 : ∫ x, 2 * (tent ℓ x * tent ℓ (x + y)) = 2 * meet ℓ y := integral_const_mul _ _
  rw [h1, h2, h3]; ring

lemma meet_ge (h : 0 < ℓ) (y : ℝ) : 1 - 3 * y ^ 2 / ℓ ^ 2 ≤ meet ℓ y := by
  by_cases hy : |y| ≤ ℓ
  · rw [meet_is h]
    have h1 : ∫ x, (tent ℓ x - tent ℓ (x + y)) ^ 2 ≤ ∫ x, (Set.Icc (-(2 * ℓ)) (2 * ℓ)).indicator (fun _ => 3 / (2 * ℓ ^ 3) * y ^ 2) x := by
      refine integral_mono ?_ ((integrable_indicator_iff measurableSet_Icc).2 (integrableOn_const (by simp))) fun x => ?_
      · have : Integrable fun x => (tent ℓ x ^ 2 + tent ℓ (x + y) ^ 2) - 2 * (tent ℓ x * tent ℓ (x + y)) := ((tent_sq_int ℓ).add ((tent_sq_int ℓ).comp_add_right y)).sub ((meet_int ℓ y).const_mul 2)
        exact this.congr (Filter.Eventually.of_forall fun x => by simp only; ring)
      · by_cases hx : x ∈ Set.Icc (-(2 * ℓ)) (2 * ℓ)
        · rw [Set.indicator_of_mem hx]
          have := tent_near h x (x + y); rwa [show x - (x + y) = -y by ring, neg_sq] at this
        · rw [Set.indicator_of_notMem hx]
          have hx2 : 2 * ℓ < |x| := by by_contra h2; exact hx (Set.mem_Icc.2 (abs_le.1 (not_lt.1 h2)))
          have h3 : ℓ ≤ |x + y| := by have := abs_sub_abs_le_abs_sub x (-y); rw [abs_neg, sub_neg_eq_add] at this; linarith
          simp only; rw [tent_out (by linarith), tent_out h3]; simp
    rw [integral_indicator measurableSet_Icc, setIntegral_const] at h1
    simp only [measureReal_def, Real.volume_Icc, smul_eq_mul] at h1
    rw [ENNReal.toReal_ofReal (by linarith)] at h1
    have e : (2 * ℓ - -(2 * ℓ)) * (3 / (2 * ℓ ^ 3) * y ^ 2) = 2 * (3 * y ^ 2 / ℓ ^ 2) := by field_simp; ring
    rw [e] at h1; linarith
  · have h1 : ℓ ^ 2 ≤ y ^ 2 := by rw [← sq_abs y]; exact pow_le_pow_left₀ h.le (not_le.1 hy).le 2
    have h2 : 1 ≤ 3 * y ^ 2 / ℓ ^ 2 := by rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg ℓ]
    linarith [meet_nn ℓ y]

lemma meet_le (h : 0 < ℓ) (y : ℝ) : meet ℓ y ≤ 1 := by
  rw [meet_is h]; have : 0 ≤ ∫ x, (tent ℓ x - tent ℓ (x + y)) ^ 2 := integral_nonneg fun _ => sq_nonneg _
  linarith

/-- **The prior on a box**: `v` has numbers apart from each other, none known, nor the length of `v`. -/
noncomputable def box (k : Type*) [Fintype k] (ℓ : ℝ) (v : k → ℝ) : ℝ := (∏ i, tent ℓ (v i)) ^ 2

lemma box_out (v : k → ℝ) (h : box k ℓ v ≠ 0) (i : k) : |v i| ≤ ℓ := by
  by_contra h1
  exact h (by rw [box, prod_eq_zero (mem_univ i) (tent_out (not_le.1 h1).le)]; simp)

theorem box_soft (h : 0 < ℓ) : Soft ((24 / ℓ ^ 2) • (1 : Matrix k k ℝ)) (box k ℓ) := by
  have cp : Continuous fun v : k → ℝ => ∏ i, tent ℓ (v i) := continuous_finsetProd _ fun i _ => (tent_cont ℓ).comp (continuous_apply i)
  have cs : HasCompactSupport (box k ℓ) := HasCompactSupport.intro (isCompact_univ_pi fun _ : k => isCompact_Icc (a := -ℓ) (b := ℓ)) fun v hv => by
    by_contra h1; exact hv fun i _ => abs_le.1 (box_out v h1 i)
  have cont : Continuous (box k ℓ) := cp.pow 2
  have one : ∫ v, box k ℓ v = 1 := by
    simp only [box, ← prod_pow]
    rw [integral_fintype_prod_volume_eq_prod (fun _ : k => fun x : ℝ => tent ℓ x ^ 2)]; simp [tent_one h]
  refine ⟨cont, fun _ => sq_nonneg _, cs, one, fun w => ?_⟩
  have i0 : Integrable (box k ℓ) := cont.integrable_of_hasCompactSupport cs
  have i1 : Integrable fun v => box k ℓ (v + w) := i0.comp_add_right w
  have hsup : HasCompactSupport fun v : k → ℝ => ∏ i, tent ℓ (v i) := HasCompactSupport.intro cs fun v hv => by
    have := image_eq_zero_of_notMem_tsupport hv; exact pow_eq_zero_iff two_ne_zero |>.1 this
  have i2 : Integrable fun v : k → ℝ => (∏ i, tent ℓ (v i)) * ∏ i, tent ℓ ((v + w) i) := (cp.mul (cp.comp (continuous_id.add continuous_const))).integrable_of_hasCompactSupport hsup.mul_right
  have e : ∫ v : k → ℝ, (∏ i, tent ℓ (v i)) * ∏ i, tent ℓ ((v + w) i) = ∏ i, meet ℓ (w i) := by
    simp only [← prod_mul_distrib, Pi.add_apply]
    exact integral_fintype_prod_volume_eq_prod (fun i : k => fun x : ℝ => tent ℓ x * tent ℓ (x + w i))
  have low : ∀ v, (∏ i, tent ℓ (v i)) * (∏ i, tent ℓ ((v + w) i)) - (box k ℓ v + box k ℓ (v + w)) / 4 ≤ har (box k ℓ v) (box k ℓ (v + w)) := fun v => by
    simp only [box]
    set a := ∏ i, tent ℓ (v i); set a' := ∏ i, tent ℓ ((v + w) i)
    rcases (add_nonneg (sq_nonneg a) (sq_nonneg a')).eq_or_lt with h1 | h1
    · have ha : a = 0 := by nlinarith [sq_nonneg a, sq_nonneg a']
      rw [har, ha]; simp; positivity
    · rw [har, le_div_iff₀ h1]; nlinarith [sq_nonneg ((a - a') ^ 2)]
  have har_int : Integrable fun v => har (box k ℓ v) (box k ℓ (v + w)) := by
    refine i0.mono' ?_ (Filter.Eventually.of_forall fun v => ?_)
    · have c2 : Continuous fun v => box k ℓ (v + w) := cont.comp (continuous_id.add continuous_const)
      have : Measurable fun v => har (box k ℓ v) (box k ℓ (v + w)) := (cont.measurable.mul c2.measurable).div (cont.measurable.add c2.measurable)
      exact this.aestronglyMeasurable
    · refine (Real.norm_of_nonneg (har_nonneg (sq_nonneg _) (sq_nonneg _))).le.trans ?_; exact har_first (sq_nonneg _) (sq_nonneg _)
  have h1 := integral_mono (i2.sub ((i0.add i1).div_const 4)) har_int low
  have h2 : ∫ v, ((∏ i, tent ℓ (v i)) * (∏ i, tent ℓ ((v + w) i)) - (box k ℓ v + box k ℓ (v + w)) / 4) = ∏ i, meet ℓ (w i) - 1 / 2 := by
    refine (integral_sub i2 ((i0.add i1).div_const 4)).trans ?_
    have h5 : ∫ v, (box k ℓ v + box k ℓ (v + w)) = 1 + 1 := by rw [integral_add i0 i1, integral_add_right_eq_self (box k ℓ) w, one]
    have h6 : ∫ v, (box k ℓ v + box k ℓ (v + w)) / 4 = 1 / 2 := by rw [integral_div, h5]; norm_num
    exact congrArg₂ _ e h6
  have h3 : 1 - ∑ i, 3 * w i ^ 2 / ℓ ^ 2 ≤ ∏ i, meet ℓ (w i) := by
    have : ∀ s : Finset k, 1 - ∑ i ∈ s, 3 * w i ^ 2 / ℓ ^ 2 ≤ ∏ i ∈ s, meet ℓ (w i) ∧ ∏ i ∈ s, meet ℓ (w i) ≤ 1 := fun s => by
      induction s using Finset.induction_on with
      | empty => simp
      | insert i s hi ih =>
        rw [sum_insert hi, prod_insert hi]
        have a1 := meet_ge h (w i); have a2 := meet_le h (w i); have a3 := meet_nn ℓ (w i)
        have a4 : 0 ≤ ∏ i ∈ s, meet ℓ (w i) := prod_nonneg fun _ _ => meet_nn _ _
        constructor
        · nlinarith [ih.1, ih.2, mul_nonneg (sub_nonneg.2 a2) (sub_nonneg.2 ih.2)]
        · nlinarith [ih.2]
    exact (this univ).1
  have h4 : w ⬝ᵥ ((24 / ℓ ^ 2) • (1 : Matrix k k ℝ)) *ᵥ w / 8 = ∑ i, 3 * w i ^ 2 / ℓ ^ 2 := by
    rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, dotProduct, mul_sum, sum_div]; exact sum_congr rfl fun i _ => by ring
  rw [h4]
  change ∫ v, ((∏ i, tent ℓ (v i)) * (∏ i, tent ℓ ((v + w) i)) - (box k ℓ v + box k ℓ (v + w)) / 4) ≤ _ at h1
  linarith

/-- A size that has room for every `v` in the box, whatever is done. -/
noncomputable def size (D : Moves k u) (ℓ Y : ℝ) (z : k → ℝ) (a : u → ℝ) : ℝ := Y + 2 * (ℓ * ∑ i, |z i| + |z ⬝ᵥ D.Q *ᵥ z| / 2 + |a ⬝ᵥ D.R *ᵥ a| / 2)

lemma size_ge (D : Moves k u) {Y : ℝ} (h : 0 ≤ ℓ) (z a) : Y ≤ size D ℓ Y z a := by
  have : 0 ≤ ∑ i, |z i| := sum_nonneg fun _ _ => abs_nonneg _
  unfold size; have := mul_nonneg h this; have := abs_nonneg (z ⬝ᵥ D.Q *ᵥ z); have := abs_nonneg (a ⬝ᵥ D.R *ᵥ a); linarith

lemma size_room (D : Moves k u) {Y : ℝ} (hY : 0 ≤ Y) {v : k → ℝ} (hv : ∀ i, |v i| ≤ ℓ) : Room D (size D ℓ Y) v := fun z a => by
  have h1 : |z ⬝ᵥ v| ≤ ℓ * ∑ i, |z i| := by
    rw [mul_sum]; refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
    rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right (hv i) (abs_nonneg _)
  obtain ⟨a1, a2⟩ := abs_le.1 h1
  obtain ⟨b1, b2⟩ := abs_le.1 (le_refl |z ⬝ᵥ D.Q *ᵥ z|)
  obtain ⟨c1, c2⟩ := abs_le.1 (le_refl |a ⬝ᵥ D.R *ᵥ a|)
  unfold Moves.pays size
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **The matrix floor with nothing left to suppose**: any `A`, `B`, `W`, any `Q ≥ 0`, `R > 0`, `v` in a box, its length not known. What any agent loses beside who is told, in the mean over the prior. -/
theorem floor_box {D : Moves k u} (χ : Kicks k X) (hQ : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.Q *ᵥ x) (hR : D.R.PosDef) {Y : ℝ} (hY : 0 < Y) (h : 0 < ℓ) {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H}
    (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) :
    3 / 32 * ∑ r ∈ range N, (D.C r * ((24 / ℓ ^ 2) • 1 + cover D χ (size D ℓ Y) b nx Y (box k ℓ) σ N r h₀)⁻¹).trace ≤
      ∫ v, box k ℓ v * (D.tells χ.W v N (b h₀) - earn (life D χ (size D ℓ Y) b nx v) σ N h₀) := by
  have hM : ∀ n, (D.M n).PosDef := fun n => by
    have h1 := (D.fine hQ (fun a ha => by simpa using hR.dotProduct_mulVec_pos ha) n).1
    have hS : (D.S n).PosSemidef := .of_dotProduct_mulVec_nonneg (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, D.S_symm]) fun x => by
      have := hQ x; have := h1 x; simp only [star_trivial, Moves.S, add_mulVec, dotProduct_add]; linarith
    exact hR.add_posSemidef (by simpa [conjTranspose_eq_transpose_of_trivial] using hS.conjTranspose_mul_mul_same D.B)
  refine (floor (χ := χ) (b := b) (nx := nx) hM hY (size_ge D h.le) (PosDef.one.smul (by positivity)) (box_soft h) σ N h₀).trans (le_of_eq ?_)
  congr 1; funext v
  by_cases hv : box k ℓ v = 0
  · rw [hv, zero_mul, zero_mul]
  · rw [loss_is hM hb (fun z a => hY.trans_le (size_ge D h.le z a)) (size_room D hY.le (box_out v hv))]
end Box

/-! ### Acts that reach everywhere for nothing: all of it worked out -/

section Free
open MeasureTheory
variable {k X H : Type*} [Fintype k] [DecidableEq k] [Fintype X] {D : Moves k k} {χ : Kicks k X} {G : (k → ℝ) → (k → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (k → ℝ) → X × Bool → H} {Y : ℝ}
variable {m : ℕ} {f : Fin m × Bool → k → ℝ} {c : k → ℝ} {ρ : ℝ}

lemma free_all (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) : ∀ n, D.ric n = 0 ∧ D.lead n = 0 := by
  have uQ : IsUnit D.Q.det := (isUnit_iff_isUnit_det _).1 hQ.isUnit
  have uBt : IsUnit D.Bᵀ.det := by rwa [det_transpose]
  have key : ∀ Z : Matrix k k ℝ, D.Aᵀ * D.Q * D.B * (D.Bᵀ * D.Q * D.B)⁻¹ * (D.Bᵀ * Z) = D.Aᵀ * Z := fun Z => by
    rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev]
    calc _ = D.Aᵀ * (D.Q * (D.B * D.B⁻¹) * D.Q⁻¹ * (D.Bᵀ⁻¹ * D.Bᵀ)) * Z := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [mul_nonsing_inv _ hB, nonsing_inv_mul _ uBt, Matrix.mul_one, Matrix.mul_one, mul_nonsing_inv _ uQ, Matrix.mul_one]
  intro n
  induction n with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    constructor
    · rw [Moves.ric, ih.1, hR, add_zero, zero_add, Matrix.mul_assoc D.Bᵀ D.Q D.A, key, Matrix.mul_assoc, sub_self]
    · rw [Moves.lead, Moves.M, Moves.S, ih.1, ih.2, hR, add_zero, add_zero, zero_add, key, sub_self]

lemma free_M (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (n) : D.M n = D.Bᵀ * D.Q * D.B := by rw [Moves.M, Moves.S, (free_all hR hB hQ n).1, hR, add_zero, zero_add]

lemma free_pos (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (n) : (D.M n).PosDef := by
  rw [free_M hR hB hQ]
  have := (Matrix.PosDef.conjTranspose_mul_mul_same hQ (B := D.B) (mulVec_injective_of_isUnit ((isUnit_iff_isUnit_det _).2 hB)))
  simpa [conjTranspose_eq_transpose_of_trivial] using this

lemma free_goes (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (n) : D.B * aims D n = D.Q⁻¹ := by
  have uBt : IsUnit D.Bᵀ.det := by rwa [det_transpose]
  rw [aims, free_M hR hB hQ, (free_all hR hB hQ n).2, add_zero, Matrix.mul_one, Matrix.mul_inv_rev, Matrix.mul_inv_rev]
  calc _ = (D.B * D.B⁻¹) * D.Q⁻¹ * (D.Bᵀ⁻¹ * D.Bᵀ) := by simp only [Matrix.mul_assoc]
    _ = _ := by rw [mul_nonsing_inv _ hB, nonsing_inv_mul _ uBt, Matrix.mul_one, Matrix.one_mul]

lemma free_left (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (n) : D.left n = 0 :=
  D.undone hR hB n (by rw [Moves.S, (free_all hR hB hQ n).1, add_zero]; exact (isUnit_iff_isUnit_det _).1 hQ.isUnit)

/-- What lies in planes at right angles is no more than all. -/
lemma bessel (hQ : D.Q.PosDef) (P : Planes D.Q⁻¹ f c) (x : k → ℝ) : ∑ j, (f j ⬝ᵥ x) ^ 2 ≤ x ⬝ᵥ D.Q *ᵥ x := by
  have uQ : IsUnit D.Q.det := (isUnit_iff_isUnit_det _).1 hQ.isUnit
  set y := D.Q⁻¹ *ᵥ (plane f *ᵥ x) with hy
  have e1 : D.Q *ᵥ y = plane f *ᵥ x := by rw [hy, mulVec_mulVec, mul_nonsing_inv _ uQ, one_mulVec]
  have h1 : 0 ≤ (x - y) ⬝ᵥ D.Q *ᵥ (x - y) := by simpa using hQ.posSemidef.dotProduct_mulVec_nonneg (x - y)
  have e2 : y ⬝ᵥ D.Q *ᵥ x = x ⬝ᵥ plane f *ᵥ x := by rw [Moves.swap D.hQ, e1]
  have e3 : y ⬝ᵥ D.Q *ᵥ y = x ⬝ᵥ plane f *ᵥ x := by
    rw [e1, dotProduct_comm, hy, plane_quad, plane_mul, sum_dotProduct]
    refine sum_congr rfl fun i _ => ?_
    rw [mulVec_sum, smul_dotProduct, dotProduct_sum, sum_eq_single i (fun j _ hj => by rw [mulVec_smul, dotProduct_smul, P.unit, ite_eq_right (Ne.symm hj), smul_zero]) (by simp), mulVec_smul, dotProduct_smul, P.unit, ite_eq_left rfl]
    simp [sq]
  rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, e2, e3, e1, plane_quad] at h1
  linarith

lemma free_asks (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (P : Planes D.Q⁻¹ f c) : Asks D f (fun _ j => D.Bᵀ *ᵥ f j) 1 where
  reads n i j := by rw [← P.unit i j, ← free_goes hR hB hQ n, ← mulVec_mulVec, dotProduct_mulVec (f i), ← mulVec_transpose]
  costs n e := by
    have h1 := bessel hQ P (D.B *ᵥ e)
    have e1 : ∀ j, (D.Bᵀ *ᵥ f j) ⬝ᵥ e = f j ⬝ᵥ D.B *ᵥ e := fun j => by rw [dotProduct_mulVec, ← mulVec_transpose]
    have e2 : e ⬝ᵥ D.M n *ᵥ e = (D.B *ᵥ e) ⬝ᵥ D.Q *ᵥ (D.B *ᵥ e) := by
      rw [free_M hR hB hQ, Matrix.mul_assoc, ← mulVec_mulVec, dotProduct_mulVec e, vecMul_transpose, ← mulVec_mulVec]
    simp only [e1]; rw [e2, one_mul]; exact h1

lemma free_felt (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (P : Planes D.Q⁻¹ f c) : Felt D χ f (fun _ => plane f) 0 2 (plane f * χ.W).trace where
  psd _ := plane_psd f
  sees _ x := (plane_quad f x).ge
  calm n x := by rw [free_left hR hB hQ, zero_mulVec, zero_dotProduct, zero_mul]
  push n e := by
    have h1 := (free_asks hR hB hQ P).costs n e
    have e1 : ∀ j, (D.Bᵀ *ᵥ f j) ⬝ᵥ e = f j ⬝ᵥ D.B *ᵥ e := fun j => by rw [dotProduct_mulVec, ← mulVec_transpose]
    simp only [e1] at h1
    rw [plane_quad]; linarith
  free _ := le_rfl

lemma free_drift (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (n v) : drift D D.Q⁻¹ n v = 0 := by
  rw [drift, free_left hR hB hQ, free_goes hR hB hQ, zero_mulVec, zero_add, sub_self]

/-- **Axes not shared**: any `A`, any `Q > 0`, any kicks. The best place is `Q⁻¹ v`, not along `v`. On `m` planes at right angles by `Q⁻¹`, any agent loses `Λ ≥ Σ A / (.. + 24 Λ + 2 ω j)`, `A = 3/32 (m Y)²`, `ω` what the kicks bring to the planes. -/
theorem free_floor (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes D.Q⁻¹ f c)
    (σ : ℕ → H → k → ℝ) (N : ℕ) (h₀ : H) {d₀ : ℝ} (hd : ∀ t, (b h₀ - D.Q⁻¹ *ᵥ world f c ρ t) ⬝ᵥ plane f *ᵥ (b h₀ - D.Q⁻¹ *ᵥ world f c ρ t) ≤ d₀) :
    ∑ j ∈ range N, 3 / 32 * (m * Y) ^ 2 / (3 / 8 * (m * Y / ρ) ^ 2 + 2 * d₀ + 24 * lost D χ G b nx f c ρ σ N h₀ + 2 * (plane f * χ.W).trace * j) ≤ lost D χ G b nx f c ρ σ N h₀ := by
  have hW : 0 ≤ (plane f * χ.W).trace := by
    have h1 := kicked χ (Z := plane f) (by simpa [IsHermitian, conjTranspose_eq_transpose_of_trivial] using (plane_psd f).1) 0
    rw [mulVec_zero, dotProduct_zero, zero_add] at h1; rw [← h1]
    exact sum_nonneg fun x _ => mul_nonneg (χ.nn x) (by rw [plane_quad]; exact sum_nonneg fun _ _ => sq_nonneg _)
  have h := level_floor (T := 0) hm hY hG hρ (free_pos hR hB hQ) hb P one_pos (free_asks hR hB hQ P) (free_felt (χ := χ) hR hB hQ P) le_rfl one_pos zero_le_two hW σ N h₀ hd (fun t => by simp [free_drift hR hB hQ])
  refine le_trans (le_of_eq (sum_congr rfl fun j _ => ?_)) h
  congr 1
  · ring
  · ring

/-- **And no kick there: the root.** `m Y √N / 23`. -/
theorem free_root (hR : D.R = 0) (hB : IsUnit D.B.det) (hQ : D.Q.PosDef) (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes D.Q⁻¹ f c) (dead : ∀ j, χ.W *ᵥ f j = 0)
    (σ : ℕ → H → k → ℝ) (N : ℕ) (h₀ : H) {d₀ : ℝ} (hd : ∀ t, (b h₀ - D.Q⁻¹ *ᵥ world f c ρ t) ⬝ᵥ plane f *ᵥ (b h₀ - D.Q⁻¹ *ᵥ world f c ρ t) ≤ d₀)
    (long : (3 / 8 * (m * Y / ρ) ^ 2 + 2 * d₀) ^ 2 ≤ 9 / 8 * (m * Y) ^ 2 * N) :
    m * Y * √(N / 512) ≤ lost D χ G b nx f c ρ σ N h₀ := by
  have hW : (plane f * χ.W).trace = 0 := by
    have : χ.W * plane f = 0 := Matrix.ext_of_mulVec_single fun j => by
      rw [← mulVec_mulVec, plane_mul, mulVec_sum, zero_mulVec]; exact sum_eq_zero fun i _ => by rw [mulVec_smul, dead, smul_zero]
    rw [trace_mul_comm, this, trace_zero]
  have F := free_felt (χ := χ) hR hB hQ P
  rw [hW] at F
  have h := level_root (T := 0) hm hY hG hρ (free_pos hR hB hQ) hb P one_pos (free_asks hR hB hQ P) F le_rfl one_pos two_pos σ N h₀ hd (fun t => by simp [free_drift hR hB hQ]) (by
    simp only [sub_zero, div_one, mul_zero, add_zero]; linarith)
  refine le_trans (le_of_eq ?_) h
  rw [sub_zero, one_mul, one_mul]; norm_num
end Free
end LinearFloor
end Bamdp

#print axioms Bamdp.LinearFloor.act_floor
#print axioms Bamdp.LinearFloor.floor
#print axioms Bamdp.LinearFloor.floor_box
#print axioms Bamdp.LinearFloor.tells_level
#print axioms Bamdp.LinearFloor.level_act
#print axioms Bamdp.LinearFloor.asks_of
#print axioms Bamdp.LinearFloor.level_floor
#print axioms Bamdp.LinearFloor.level_root
#print axioms Bamdp.LinearFloor.Dead.felt
#print axioms Bamdp.LinearFloor.reach
#print axioms Bamdp.LinearFloor.quiet_dead
#print axioms Bamdp.LinearFloor.settled_symm
#print axioms Bamdp.LinearFloor.settled_worth
#print axioms Bamdp.LinearFloor.settled_best
#print axioms Bamdp.LinearFloor.free_floor
#print axioms Bamdp.LinearFloor.free_root
