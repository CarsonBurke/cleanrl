import BamdpGait

/-!
# A reading of `BamdpGait`

A swing that reaches every direction needn't bring a logarithm. `s2` counts all of the swing; only a swing that goes its own way, not that of the aim, tells for nothing.
* `along_root`: if each key is a number of size `ℓ` at most times its part in the ball, any agent lacks `0.11 m (Y / ℓ) √N`, for every `N ≥ (m Y / ℓ)²`. Such a key tells no more than its part in the ball would at `Y / ℓ`: each pay is that one's, turned round by a coin of known odds (`same_toll`).
* `surge`: a stride of two acts for one aim `a`, with keys `(1 + s) a` and `(1 - s) a`. It is a `Swing` (`surge_swing`), and on every circle there is an act whose swing is `s²` (`surge_all`), as on the wheel of `wheel_log`. The root stays, and `seeks` has its order (`surge_root`).
* `until_when`: `floor_until` speaks of no life at all if `s2 > #I / m`.
* `lean_free`: on the wheel the lean is the same for every aim; no choice of aim bears on it.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Gait
namespace Along
open Ladder LossyMemory HeldPlan NearBest
open Account hiding off

section Same
variable {G U X H k : Type*} [Fintype X] [Fintype k] {Q : Map G U X} {φ α : G → U → k → ℝ} {c : G → U → ℝ} {Y ℓ : ℝ}

/-- The moves, and beside them a coin that is true with odds `(1 + c / ℓ) / 2`. -/
noncomputable def coin (Q : Map G U X) (c : G → U → ℝ) (hℓ : 0 < ℓ) (hc : ∀ g u, |c g u| ≤ ℓ) : Map G U (X × Bool) where
  c g u x := Q.c g u x.1 * ((1 + (if x.2 then 1 else -1) * (c g u / ℓ)) / 2)
  go g u x := Q.go g u x.1
  nn g u x := by
    have h : |c g u / ℓ| ≤ 1 := by rw [abs_div, abs_of_pos hℓ, div_le_one hℓ]; exact hc g u
    have := abs_le.1 h
    refine mul_nonneg (Q.nn _ _ _) ?_
    split_ifs <;> linarith
  one g u := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun x _ => ?_) (Q.one g u)
    rw [Fintype.sum_bool]; simp only [ite_true, Bool.false_eq_true, ite_false]; ring

/-- The record, written from the pay as the coin leaves it. -/
def turned (nx : H → U → X × Bool → H) (h : H) (u : U) (o : (X × Bool) × Bool) : H := nx h u (o.1.1, if o.1.2 then o.2 else !o.2)

/-- **The two lives are one to any agent.** -/
theorem same_toll (hφ : ∀ g u, φ g u = c g u • α g u) (hℓ : 0 < ℓ) (hc : ∀ g u, |c g u| ≤ ℓ) (K : Small φ Y) (K' : Small α (Y / ℓ)) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (e : ℕ → H → ℝ) :
    ∀ n h, toll (life Q K hv b nx) σ e n h = toll (life (coin Q c hℓ hc) K' hv b (turned nx)) σ e n h
  | 0, _ => rfl
  | n + 1, h => by
    have hY := K.pos
    rw [toll, toll]
    simp only [same_toll hφ hℓ hc K K' hv σ e n]
    congr 1
    refine (mean_two K hv h (σ n h) fun o => toll (life (coin Q c hℓ hc) K' hv b (turned nx)) σ e n (nx h (σ n h) o)).trans ?_
    refine Eq.trans ?_ (mean_two (Q := coin Q c hℓ hc) K' hv h (σ n h) fun o => toll (life (coin Q c hℓ hc) K' hv b (turned nx)) σ e n (turned nx h (σ n h) o)).symm
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun x _ => ?_
    rw [Fintype.sum_bool, hφ]
    simp only [coin, turned, ite_true, Bool.false_eq_true, ite_false, Bool.not_true, Bool.not_false, smul_dotProduct, smul_eq_mul]
    field_simp; ring
end Same

section Root
open MeasureTheory Complex
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {c : G → U → ℝ} {Y ℓ : ℝ} {b : H → G} {nx : H → U → X × Bool → H}

/-- **A swing along the aim leaves the root**, for every long life. -/
theorem along_root (hm : 0 < m) (hφ : ∀ g u, φ g u = c g u • α g u) (hℓ : 0 < ℓ) (hc : ∀ g u, |c g u| ≤ ℓ) (K : Small φ Y) (hY : 2 * ℓ ≤ Y) (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (σ : ℕ → H → U) {N : ℕ} (hN : (m * (Y / ℓ)) ^ 2 ≤ N) (h₀ : H) :
    0.11 * m * (Y / ℓ * √N) ≤ lacked hm K Q α b nx σ N h₀ := by
  have K' : Small α (Y / ℓ) := ⟨div_pos K.pos hℓ, fun g u v hv => (dot_le (hα g u) hv).trans (by rw [le_div_iff₀ two_pos, le_div_iff₀ hℓ]; linarith)⟩
  have h := floor_root (Q := coin Q c hℓ hc) (b := b) (nx := turned nx) hm K' hα univ (by simpa using hm) (fun g u => by simp [on]) σ hN h₀
  rw [card_univ, Fintype.card_fin] at h
  refine h.trans (le_of_eq ?_)
  unfold lacked
  exact integral_congr_ae (Filter.Eventually.of_forall fun t => (same_toll hφ hℓ hc K K' (dir_sq hm t).le σ _ N h₀).symm)
end Root

/-! ### A body that surges -/

section Surge
variable {k : Type*} [Fintype k] {s Y : ℝ}

/-- The place: between strides, or in the midst of one with its aim. An aim is taken between strides only. -/
def surge (k : Type*) [Fintype k] : Map (Option (Ball k)) (Ball k) Unit where
  c _ _ _ := 1
  go g u _ := match g with
    | none => some u
    | some _ => none
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- The aim in force. -/
def aim (g : Option (Ball k)) (u : Ball k) : k → ℝ := (g.getD u).1

/-- How strongly it pushes. -/
def push (s : ℝ) (g : Option (Ball k)) (_ : Ball k) : ℝ := if g.isSome then 1 - s else 1 + s

/-- Its keys. -/
def drive (s : ℝ) (g : Option (Ball k)) (u : Ball k) : k → ℝ := push s g u • aim g u

/-- What it holds back in the midst of a stride. -/
def held (s : ℝ) (g : Option (Ball k)) : k → ℝ := match g with
  | none => 0
  | some a => -(s • a.1)

lemma push_le (hs : 0 ≤ s) (g : Option (Ball k)) (u) : |push s g u| ≤ 1 + s := by
  unfold push; split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩

lemma aim_ball (g : Option (Ball k)) (u : Ball k) : aim g u ⬝ᵥ aim g u ≤ 1 := (g.getD u).2

lemma surge_swing (hs : 0 ≤ s) : Swing (surge k) (drive s) aim (held s) s where
  ball := aim_ball
  key g u w := by
    cases g <;> simp [drive, push, aim, held, surge, smul_dotProduct] <;> ring
  near g w hw := by
    cases g with
    | none => simpa [held] using hs
    | some a =>
      simp only [held, neg_dotProduct, smul_dotProduct, smul_eq_mul, abs_neg, abs_mul, abs_of_nonneg hs]
      exact mul_le_of_le_one_right hs (dot_le a.2 hw)

lemma surge_small (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) : Small (drive (k := k) s) Y where
  pos := by linarith
  half g u v hv := by
    rw [drive, smul_dotProduct, smul_eq_mul, abs_mul]
    have := mul_le_mul (push_le hs g u) (dot_le (aim_ball g u) hv) (abs_nonneg _) (by linarith : (0 : ℝ) ≤ 1 + s)
    linarith

/-- The way for an aim: that aim, always. -/
def stride (_ : Option (Ball k)) (a : Ball k) : Ball k := a

lemma surge_goes (hs : 0 ≤ s) : Goes (surge k) (drive s) stride (2 * (1 + s)) := fun a w hw K g => by
  have key : ∀ K : ℕ, (gap (surge k) (drive s) stride a w K none = 0 ∨ gap (surge k) (drive s) stride a w K none = s * (a.1 ⬝ᵥ w)) ∧
      (gap (surge k) (drive s) stride a w K (some a) = 0 ∨ gap (surge k) (drive s) stride a w K (some a) = -(s * (a.1 ⬝ᵥ w))) := fun K => by
    induction K with
    | zero => simp [gap_zero]
    | succ K ih =>
      have e1 : gap (surge k) (drive s) stride a w (K + 1) none = s * (a.1 ⬝ᵥ w) + gap (surge k) (drive s) stride a w K (some a) := by
        rw [gap_step]; simp [surge, drive, push, aim, stride, smul_dotProduct]; ring
      have e2 : gap (surge k) (drive s) stride a w (K + 1) (some a) = -(s * (a.1 ⬝ᵥ w)) + gap (surge k) (drive s) stride a w K none := by
        rw [gap_step]; simp [surge, drive, push, aim, stride, smul_dotProduct]; ring
      rw [e1, e2]
      constructor
      · rcases ih.2 with h | h <;> rw [h] <;> simp
      · rcases ih.1 with h | h <;> rw [h] <;> simp
  have a1 := abs_le.1 (dot_le a.2 hw)
  have none_le : ∀ K : ℕ, |gap (surge k) (drive s) stride a w K none| ≤ s := fun K => by
    rcases (key K).1 with h | h <;> rw [h]
    · simpa using hs
    · rw [abs_mul, abs_of_nonneg hs]; exact mul_le_of_le_one_right hs (dot_le a.2 hw)
  cases g with
  | none => exact (none_le K).trans (by linarith)
  | some a' =>
    cases K with
    | zero => rw [gap_zero, abs_zero]; linarith
    | succ K =>
      have e : gap (surge k) (drive s) stride a w (K + 1) (some a') = (1 - s) * (a'.1 ⬝ᵥ w) - a.1 ⬝ᵥ w + gap (surge k) (drive s) stride a w K none := by
        rw [gap_step]; simp [surge, drive, push, aim, stride, smul_dotProduct]
      have h1 := abs_le.1 (none_le K)
      have h2 := abs_le.1 (dot_le a'.2 hw)
      rw [e, abs_le]
      constructor <;> nlinarith [mul_nonneg hs (sub_nonneg.2 h2.2), mul_nonneg hs (by linarith [h2.1] : 0 ≤ a'.1 ⬝ᵥ w + 1)]
end Surge

section Both
open MeasureTheory Complex
variable {m : ℕ} {s Y : ℝ}

/-- Its swing reaches every circle, by `s²`, as that of the wheel does. -/
theorem surge_all (i : Fin m) : ∃ u : Ball (Fin m × Bool), on (drive s none u - aim none u) i = s ^ 2 :=
  ⟨⟨Pi.single (i, true) 1, by simp⟩, by simp [on, drive, push, aim, add_smul]⟩

/-- **A swing that reaches every direction, and the root for good.** No agent loses less than `0.11 m Y √N / (1 + s) - 2 s` beside 1 an act, and `seeks` in no world more than `8 m Y √N + (2 m + 1) (2 Y + 2) + 4 m`. -/
theorem surge_root (hm : 0 < m) (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) {N : ℕ} (hN0 : 0 < N) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    (∀ {H : Type*} {b : H → Option (Ball (Fin m × Bool))} {nx : H → Ball (Fin m × Bool) → Unit × Bool → H}, (∀ h u o, b (nx h u o) = (surge _).go (b h) u o.1) → ∀ (σ : ℕ → H → Ball (Fin m × Bool)) (h₀ : H), (m * (Y / (1 + s))) ^ 2 ≤ N →
      0.11 * m * (Y / (1 + s) * √N) - 2 * s ≤ ∫ t, (N - earn (lifeAt hm (surge_small hs hY) (surge _) b nx t) σ N h₀) ∂even m) ∧
    ∀ {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v = 1), N - earn (life (surge _) (surge_small hs hY) hv.le Prod.fst (jot (surge _) Y ⌈Y * √N⌉₊)) (seeks stride) N (none, 0, 0, 0) ≤
      8 * m * (Y * √N) + (2 * m + 1) * (2 * Y + 2) + 4 * m := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  have hs1 : 0 < 1 + s := by linarith
  have hY0 : 0 < Y := by linarith
  refine ⟨fun {H b nx} hb σ h₀ hN => ?_, fun {v} hv => ?_⟩
  · have h1 := along_root (Q := surge (Fin m × Bool)) (b := b) (nx := nx) hm (fun _ _ => rfl) hs1 (push_le hs) (surge_small hs hY) hY aim_ball σ hN h₀
    have h2 := lost_least hm (surge_small hs hY) (surge_swing hs) hb σ N h₀
    exact (sub_le_sub_right h1 _).trans h2
  · have h := seeks_most (Q := surge (Fin m × Bool)) (J := 0) (Z := Y) (surge_small hs hY) hv (surge_goes hs) le_rfl hY0 (by simp) (calm_sure (fun _ _ => ⟨(), rfl⟩) v) hN0 none
    have ed : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp [mul_comm]
    rw [ed] at h
    have m0 : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    have a1 : (2 * (1 + s)) ^ 2 / Y ^ 2 ≤ 1 := (div_le_one (by positivity)).2 (pow_le_pow_left₀ (by linarith) hY 2)
    have a2 := mul_le_mul_of_nonneg_left a1 (by positivity : (0 : ℝ) ≤ 2 * (2 * m + 1))
    have a3 := mul_le_mul_of_nonneg_left hY (by positivity : (0 : ℝ) ≤ 2 * m + 1)
    have a4 : 0 ≤ (2 * (m : ℝ) + 1) * Y := by positivity
    rw [← mul_div_assoc] at a2
    linarith
end Both

/-- What `floor_until` asks of `N` can be had only for a small swing. -/
theorem until_when {m n N : ℕ} {Y s2 : ℝ} (hm : 0 < m) (hY : 0 < Y) (h2 : 0 ≤ s2) (hN : (m * Y) ^ 2 ≤ N) (hN2 : s2 * √N ≤ n * Y) : s2 ≤ n / m := by
  have h := (mul_le_mul_of_nonneg_left (Real.le_sqrt_of_sq_le hN) h2).trans hN2
  rw [le_div_iff₀ (Nat.cast_pos.2 hm)]
  exact le_of_mul_le_mul_right (by linarith : s2 * m * Y ≤ n * Y) hY

/-- On the wheel two aims differ by the aims alone: the lean comes whatever the aim. -/
theorem lean_free {k : Type*} [Fintype k] [DecidableEq k] (c : ℕ → k) (s p : ℝ) (j : ℕ) (a a' : Ball k) : spoke c s p j (true, a) - spoke c s p j (true, a') = a.1 - a'.1 := by
  simp [spoke]

end Along
end Gait
end Bamdp

#print axioms Bamdp.Gait.Along.same_toll
#print axioms Bamdp.Gait.Along.along_root
#print axioms Bamdp.Gait.Along.surge_all
#print axioms Bamdp.Gait.Along.surge_root
#print axioms Bamdp.Gait.Along.until_when
#print axioms Bamdp.Gait.Along.lean_free
