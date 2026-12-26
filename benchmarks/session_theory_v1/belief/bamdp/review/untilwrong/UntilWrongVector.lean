import BamdpOneVector
import UntilWrongSlow

/-!
# A reading of `BamdpOneVector`

* `carried`: with finitely many places `Carries` always holds, without error, for the chances of the next place as keys; then `|j|` is the number of places. So `Carries` asks nothing there but that `j` be small.
* `finite`: so on any finite body where no act, anywhere, keeps it from `z` for long, `one_vector` holds with nothing left to ask of the ways: chance in moves and pay, a pay not known, any step. `loop_vector`: such a body of three places that is no `ride` with a stop common to all acts (`loop_no_stop`), and whose acts change where one goes; `T = 3`.
* `no_home`: `Comes` is to a POINT. If from some places all that can be met is not `z`, no `T` will do. So a drift on the circle without stops is outside (`drift_no_home`).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OneVector
namespace Checks
open LossyMemory hiding worth told
open Ladder Account HeldPlan SlowActs

section Finite
variable {G A X : Type*} [Fintype X] [Fintype A] [Nonempty A] [Fintype G] [DecidableEq G] [DecidableEq A] {Q : Map G A X}

/-- The chance of each place after an act. -/
def law (Q : Map G A X) (g : G) (a : A) (g' : G) : ℝ := ∑ x, if Q.go g a x = g' then Q.c g a x else 0

lemma law_ahead (f : G → ℝ) (g : G) (a : A) : law Q g a ⬝ᵥ f = ahead Q f g a := by
  simp only [dotProduct, law, ahead, sum_mul, ite_mul, zero_mul]
  rw [sum_comm]
  exact sum_congr rfl fun x _ => by rw [sum_ite_eq]; simp

/-- **Finitely many places carry themselves.** -/
theorem carried : Carries Q (law Q) id 0 := fun f r _ g => ⟨0, fun a => by rw [id, law_ahead]; simp⟩

/-- On any map, a pay for each act at each place, seen give or take 1. -/
noncomputable def fair (Q : Map G A X) (w : G × A → ℝ) : World Q (X × Bool) where
  p g a o := Q.c g a o.1 * (1 / 2)
  pay g a o := w (g, a) + if o.2 then 1 else -1
  come g a o := Q.go g a o.1
  nn g a o := mul_nonneg (Q.nn _ _ _) (by norm_num)
  one g a := by rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool, ← mul_add]; norm_num; exact Q.one g a
  moves g a f := by rw [Fintype.sum_prod_type]; exact sum_congr rfl fun x _ => by rw [Fintype.sum_bool]; ring

lemma fair_r (w : G × A → ℝ) (g : G) (a : A) : (fair Q w).r g a = w (g, a) := by
  simp only [World.r, fair]; rw [Fintype.sum_prod_type]
  have : ∀ x, ∑ y : Bool, Q.c g a x * (1 / 2) * (w (g, a) + if y then 1 else -1) = Q.c g a x * w (g, a) := fun x => by rw [Fintype.sum_bool]; simp; ring
  simp only [this]; rw [← sum_mul, Q.one, one_mul]

/-- **Both demands met by a thing of the body alone**, on finitely many places: whatever the pays `w`, any step, any number of acts, against any agent. -/
theorem finite [Nonempty G] {w : G × A → ℝ} {t : G → ℝ} {z g₀ : G} {T v S E s D R η : ℝ} {N : ℕ} (ht : ∀ g, 0 ≤ t g ∧ t g ≤ T) (home : ∀ g a, 1 + ahead Q (SlowActs.off z t) g a ≤ t g)
    (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hs : 0 < s) (hS0 : 0 ≤ S) (hS : w ⬝ᵥ w ≤ S ^ 2)
    (hE : E = reach (G × A) 0 1 S 1 v N) (hD : D = S + √(E + (1 + 0) ^ 2 / v)) (hR : R = 2 * D * √1 + E / (2 * s) * 1)
    {H : Type*} {L : Life H A (X × Bool)} {b : H → G} (C : Over (fair Q w) L b) (σ : ℕ → H → A) {x₀ : H} :
    let φ : G → A → G × A → ℝ := fun g a => Pi.single (g, a) 1
    earn L σ N x₀ - earn (moved (fair Q w) (written φ v (square φ E s D)) (keys φ (law Q)) (voice Q z φ id E s D) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (E * (v + 1) / s * nats (G × A) 1 v N + N * s) + 2 * T * (√(N * (nats (G × A) 1 v N / v)) + (√E + E / (2 * s)) * nats (G × A) 1 v N) + Real.log (Fintype.card A) / η + (9 * (R * T) + 2 * R) := by
  intro φ
  have h := one_vector (W := fair Q w) (φ := φ) (χ := law Q) (Λ := id) (w := w) (ζ := 0) (Y := 1) (B := 1) (ε := 0) (z := z) (T := T) hη hN hv one_pos hs hS0 ((ht z).1.trans (ht z).2)
    (fun g a => by rw [fair_r]; simp [φ]) (fun g a o _ => by rw [fair_r]; simp only [fair, add_sub_cancel_left]; split_ifs <;> norm_num) hS (fun g a => by simp [φ]) hE hD hR carried
    (fun n h _ => SlowActs.Checks.everyway ht home (force_way _ _)) C σ (g₀ := g₀) (x₀ := x₀)
  refine h.trans (le_of_eq ?_)
  rw [Real.sqrt_one]; ring
end Finite

/-! ### Three places -/

section Loop
/-- From home (`none`) an act picks a room, and gets it by `3 / 4`. From the far room (`some true`) it goes home, or by way of the near one. From the near room (`some false`), home. -/
noncomputable def loop : Map (Option Bool) Bool Bool where
  c _ _ x := if x then 3 / 4 else 1 / 4
  go g a x := match g with
    | none => some (if x then a else !a)
    | some true => if a then some false else none
    | some false => none
  nn _ _ x := by cases x <;> norm_num
  one _ _ := by rw [Fintype.sum_bool]; norm_num

/-- No place is one that every act, from everywhere, may lead to. -/
theorem loop_no_stop (z : Option Bool) : ∃ g a, ∀ x, loop.go g a x ≠ z := by
  rcases z with _ | z
  · exact ⟨none, true, fun x => by simp [loop]⟩
  · exact ⟨some false, true, fun x => by simp [loop]⟩

/-- The time to home. -/
noncomputable def left : Option Bool → ℝ
  | none => 3
  | some true => 2
  | some false => 1

/-- **Not only on a ride.** -/
theorem loop_vector {w : Option Bool × Bool → ℝ} {g₀ : Option Bool} {v S E s D R η : ℝ} {N : ℕ} (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hs : 0 < s) (hS0 : 0 ≤ S) (hS : w ⬝ᵥ w ≤ S ^ 2)
    (hE : E = reach (Option Bool × Bool) 0 1 S 1 v N) (hD : D = S + √(E + (1 + 0) ^ 2 / v)) (hR : R = 2 * D * √1 + E / (2 * s) * 1)
    {H : Type*} {L : Life H Bool (Bool × Bool)} {b : H → Option Bool} (C : Over (fair loop w) L b) (σ : ℕ → H → Bool) {x₀ : H} :
    let φ : Option Bool → Bool → Option Bool × Bool → ℝ := fun g a => Pi.single (g, a) 1
    earn L σ N x₀ - earn (moved (fair loop w) (written φ v (square φ E s D)) (keys φ (law loop)) (voice loop none φ id E s D) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (E * (v + 1) / s * nats (Option Bool × Bool) 1 v N + N * s) + 2 * 3 * (√(N * (nats (Option Bool × Bool) 1 v N / v)) + (√E + E / (2 * s)) * nats (Option Bool × Bool) 1 v N) + Real.log (Fintype.card Bool) / η + (9 * (R * 3) + 2 * R) :=
  finite (t := left) (z := none) (fun g => by rcases g with _ | _ | _ <;> simp only [left] <;> norm_num)
    (fun g a => by
      simp only [ahead, Fintype.sum_bool]
      rcases g with _ | _ | _ <;> cases a <;> simp [loop, SlowActs.off, left] <;> norm_num)
    hη hN hv hs hS0 hS hE hD hR C σ
end Loop

/-! ### Home is a point -/

section Point
variable {G A X : Type*} [Fintype X] [Fintype A] {Q : Map G A X} {π : G → A → ℝ} {z : G}

/-- **Places from which `z` is never met have no `T`.** -/
theorem no_home (hπ : IsWay π) (S : G → Prop) (hz : ¬ S z) {g₀ : G} (h0 : S g₀) (stay : ∀ g a x, S g → 0 < Q.c g a x → S (Q.go g a x)) (T : ℝ) : ¬ Comes Q π z T := by
  rintro ⟨t, ht, hs⟩
  have key : ∀ n : ℕ, ∀ g, S g → (n : ℝ) ≤ t g := fun n => by
    induction n with
    | zero => intro g _; simpa using (ht g).1
    | succ n ih =>
      intro g hg
      have h1 : ∀ a, (n : ℝ) ≤ ahead Q (SlowActs.off z t) g a := fun a => by
        rw [← ahead_const (Q := Q) (n : ℝ) g a]
        refine sum_le_sum fun x _ => ?_
        rcases (Q.nn g a x).eq_or_lt with h | h
        · rw [← h, zero_mul, zero_mul]
        · have hS := stay g a x hg h
          have : Q.go g a x ≠ z := fun e => hz (e ▸ hS)
          refine mul_le_mul_of_nonneg_left ?_ h.le
          simp only [SlowActs.off]; rw [ite_eq_right this]; exact ih _ hS
      have h2 : (n : ℝ) ≤ push Q π (SlowActs.off z t) g := by
        rw [← one_mul (n : ℝ), ← hπ.one g, sum_mul]
        exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h1 a) (hπ.nn g a)
      have := hs g
      push_cast; linarith
  obtain ⟨n, hn⟩ := exists_nat_gt T
  linarith [key n g₀ h0, (ht g₀).2]

/-- A turn of the circle that never meets a place twice, whatever is done: no place is home, for any way. -/
theorem drift_no_home {Q : Map (AddCircle (1 : ℝ)) A X} {α : AddCircle (1 : ℝ)} (h : ¬IsOfFinAddOrder α) (hQ : ∀ g a x, Q.go g a x = g + α) {π : AddCircle (1 : ℝ) → A → ℝ} (hπ : IsWay π) (z : AddCircle (1 : ℝ)) (T : ℝ) : ¬ Comes Q π z T :=
  no_home hπ (fun g => ∃ n : ℕ, g = z + (n + 1) • α) (fun ⟨n, hn⟩ => by
    have := never_twice h z (show z + 0 • α = z + (n + 1) • α by rw [zero_smul, add_zero]; exact hn)
    omega) (g₀ := z + (0 + 1) • α) ⟨0, rfl⟩ (fun g a x ⟨n, hn⟩ _ => ⟨n + 1, by rw [hQ, hn, add_assoc, ← succ_nsmul]⟩) T
end Point
end Checks
end OneVector
end Bamdp

#print axioms Bamdp.OneVector.Checks.carried
#print axioms Bamdp.OneVector.Checks.finite
#print axioms Bamdp.OneVector.Checks.loop_no_stop
#print axioms Bamdp.OneVector.Checks.loop_vector
#print axioms Bamdp.OneVector.Checks.no_home
#print axioms Bamdp.OneVector.Checks.drift_no_home
