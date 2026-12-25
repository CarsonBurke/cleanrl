import BamdpPracticeLinked

/-!
# A learner that can go back, with losses unknown until seen

`restart_seen`: `restart` of `BamdpPracticeLinked` for losses that are seen only afterwards and are at most `b`: `4 ρ (loss of any agent + e + b)`, with `e` and `b` once each.
All that affects learning has to be in the state that goes back: weights, optimiser, normaliser, buffers and critic. The record of what was seen is kept.
-/

/-! `Learner.restart` when the loss of a practice is NOT known beforehand, only seen afterwards and at most `b`. -/
open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Seen
variable {Θ I O W : Type*} [MeasurableSpace Θ] (L : Learner Θ I O W) (ℓ : I → W → O → ℝ≥0∞) (b e : ℝ≥0∞)

/-- The weights a practice starts from: `(true, i)` puts the first ones back. -/
def base (i : Bool × I) (x : W) : W := if i.1 then L.x0 else x

/-- What an agent really loses: practice `i` from weights `x` loses `ℓ i x o` if it shows `o`. In world `θ` its mean is not known to the agent. Putting the first weights back costs `e`. -/
noncomputable def late : Learner Θ (Bool × I) O (W × ℝ≥0∞) where
  x0 := (L.x0, b)
  move i o x := (L.move i.2 o (base L i x.1), ℓ i.2 (base L i x.1) o)
  q i x := L.q i.2 (base L i x.1)
  c i x := min x.2 b + if i.1 then e else 0
  q_meas i _ o := L.q_meas i.2 _ o
  q_one i _ θ := L.q_one i.2 _ θ

/-- The weights after `H`. -/
def weights (H : List ((Bool × I) × O)) : W := match H with
  | [] => L.x0
  | s :: H => L.move s.1.2 s.2 (base L s.1 (weights H))

/-- The true process. -/
noncomputable def real [Countable O] : Process Θ (Bool × I) O where
  p i H θ o := L.q i.2 (base L i (weights L H)) θ o
  g i H θ := (∑' o, L.q i.2 (base L i (weights L H)) θ o * ℓ i.2 (base L i (weights L H)) o) + if i.1 then e else 0
  p_meas i _ o := L.q_meas i.2 _ o
  g_meas i H := (Measurable.tsum fun o => (L.q_meas i.2 _ o).mul_const _).add_const _
  p_one i _ θ := L.q_one i.2 _ θ

variable {L ℓ b e} {μ : Measure Θ} [IsFiniteMeasure μ] [Countable O] {N : ℕ} {ρ : ℝ≥0∞}

lemma state_fst (H : List ((Bool × I) × O)) : ((late L ℓ b e).state H).1 = weights L H := by
  induction H with
  | nil => rfl
  | cons s H ih => rw [Learner.state, weights, ← ih]; rfl

lemma like_same (H : List ((Bool × I) × O)) (θ : Θ) : (real L ℓ e).like H θ = (late L ℓ b e).proc.like H θ := by
  induction H with
  | nil => rfl
  | cons s H ih =>
    rw [Process.like, Process.like, ih]
    change _ * L.q s.1.2 (base L s.1 (weights L H)) θ s.2 = _ * L.q s.1.2 (base L s.1 ((late L ℓ b e).state H).1) θ s.2
    rw [state_fst]

lemma mass_same (H : List ((Bool × I) × O)) : (real L ℓ e).mass μ H = (late L ℓ b e).proc.mass μ H := lintegral_congr fun θ => like_same H θ

lemma snd_le (hb : ∀ i x o, ℓ i x o ≤ b) (H : List ((Bool × I) × O)) : ((late L ℓ b e).state H).2 ≤ b := by
  cases H with
  | nil => exact le_rfl
  | cons s H => exact hb _ _ _

lemma toll_late (hb : ∀ i x o, ℓ i x o ≤ b) (i : Bool × I) (H : List ((Bool × I) × O)) : (late L ℓ b e).proc.toll μ i H =
    ((late L ℓ b e).state H).2 * (late L ℓ b e).proc.mass μ H + (if i.1 then e else 0) * (late L ℓ b e).proc.mass μ H := by
  rw [Learner.toll_state, ← add_mul]
  change (min ((late L ℓ b e).state H).2 b + _) * _ = _
  rw [min_eq_left (snd_le hb H)]

lemma toll_real (i : Bool × I) (H : List ((Bool × I) × O)) : (real L ℓ e).toll μ i H =
    ∑' o, ((late L ℓ b e).state ((i, o) :: H)).2 * (late L ℓ b e).proc.mass μ ((i, o) :: H) + (if i.1 then e else 0) * (late L ℓ b e).proc.mass μ H := by
  have h1 : ∀ θ, (real L ℓ e).like H θ * (real L ℓ e).g i H θ = (∑' o, ((late L ℓ b e).state ((i, o) :: H)).2 * (late L ℓ b e).proc.like ((i, o) :: H) θ) +
      (if i.1 then e else 0) * (late L ℓ b e).proc.like H θ := by
    intro θ
    rw [like_same (b := b)]
    change _ * ((∑' o, L.q i.2 (base L i (weights L H)) θ o * ℓ i.2 (base L i (weights L H)) o) + _) = _
    rw [mul_add, ← ENNReal.tsum_mul_left, mul_comm _ (if i.1 then e else 0)]
    congr 1
    refine tsum_congr fun o => ?_
    change _ = ℓ i.2 (base L i ((late L ℓ b e).state H).1) o * ((late L ℓ b e).proc.like H θ * L.q i.2 (base L i ((late L ℓ b e).state H).1) θ o)
    rw [state_fst]; ring
  have hm : ∀ H, Measurable ((late L ℓ b e).proc.like H) := Process.like_meas
  rw [Process.toll, lintegral_congr h1, lintegral_add_right _ ((hm H).const_mul _), lintegral_tsum fun o => ((hm _).const_mul _).aemeasurable, lintegral_const_mul _ (hm H)]
  congr 1
  exact tsum_congr fun o => lintegral_const_mul _ (hm _)

/-- Reckoning with the last loss seen: over `n` episodes the two accounts differ by what was seen last. -/
lemma accounts (hb : ∀ i x o, ℓ i x o ≤ b) (r : List ((Bool × I) × O) → Bool × I) : ∀ n H,
    (real L ℓ e).play μ r n H + ((late L ℓ b e).state H).2 * (late L ℓ b e).proc.mass μ H ≤ (late L ℓ b e).proc.play μ r n H + b * (late L ℓ b e).proc.mass μ H ∧
    (late L ℓ b e).proc.play μ r n H ≤ (real L ℓ e).play μ r n H + ((late L ℓ b e).state H).2 * (late L ℓ b e).proc.mass μ H
  | 0, H => ⟨by simp only [Process.play, zero_add]; exact mul_le_mul_left (snd_le hb H) _, zero_le⟩
  | n + 1, H => by
    have ih := fun o => accounts hb r n ((r H, o) :: H)
    have hs := Process.mass_split (X := (late L ℓ b e).proc) (μ := μ) (r H) H
    rw [Process.play, Process.play, toll_late hb, toll_real (b := b)]
    set F := (if (r H).1 then e else 0) * (late L ℓ b e).proc.mass μ H
    set V := ((late L ℓ b e).state H).2 * (late L ℓ b e).proc.mass μ H
    constructor
    · calc _ = V + F + ∑' o, ((real L ℓ e).play μ r n ((r H, o) :: H) + ((late L ℓ b e).state ((r H, o) :: H)).2 * (late L ℓ b e).proc.mass μ ((r H, o) :: H)) := by
            rw [CompleteLattice.summable.tsum_add CompleteLattice.summable]; ring
        _ ≤ V + F + ∑' o, ((late L ℓ b e).proc.play μ r n ((r H, o) :: H) + b * (late L ℓ b e).proc.mass μ ((r H, o) :: H)) := add_le_add le_rfl (tsum_le_tsum fun o => (ih o).1)
        _ = _ := by rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, hs]; ring
    · calc _ ≤ V + F + ∑' o, ((real L ℓ e).play μ r n ((r H, o) :: H) + ((late L ℓ b e).state ((r H, o) :: H)).2 * (late L ℓ b e).proc.mass μ ((r H, o) :: H)) :=
            add_le_add le_rfl (tsum_le_tsum fun o => (ih o).2)
        _ = _ := by rw [CompleteLattice.summable.tsum_add CompleteLattice.summable]; ring

/-- **A learner that can put its first weights back, whose losses are unknown until seen.** Skills may act on each other in any way, and the prior is any. What a practice loses is seen in what it shows and is
at most `b`; its mean may hang on the hidden world. The agent runs campaigns of least price for the account in which each practice is charged the loss seen last (`b` at the very start). It loses at most `4 ρ` times
(what any agent loses, the fee `e` once, and `b` once). -/
theorem restart_seen (hbt : b ≠ ⊤) (het : e ≠ ⊤) (hb : ∀ i x o, ℓ i x o ≤ b) (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) {P : List ((Bool × I) × O) → Campaign (Bool × I) O}
    (hP : (late L ℓ b e).proc.Greedy μ N Set.univ ρ P) (i0 : Bool × I) (σ : List ((Bool × I) × O) → Bool × I) :
    (real L ℓ e).play μ (runs i0 P) N [] ≤ 4 * ρ * ((real L ℓ e).play μ σ N [] + (b + e) * μ Set.univ) := by
  have h := Learner.restart (L := late L ℓ b e) (μ := μ) (B := b + e) (e := e) (fun i => (true, i.2)) (ENNReal.add_ne_top.2 ⟨hbt, het⟩)
    (fun i x => add_le_add (min_le_right _ _) (by split_ifs; exacts [le_rfl, zero_le])) (fun i x θ o => by simp [late, base]) (fun i o x => by simp [late, base])
    (fun i x => add_le_add ((min_le_right _ _).trans (by simp [late])) (le_of_eq (ite_eq_left rfl))) hρ hρt hP i0 σ
  have h1 := (accounts (L := L) (b := b) (μ := μ) (e := e) hb (runs i0 P) N []).1
  have h2 := (accounts (L := L) (b := b) (μ := μ) (e := e) hb σ N []).2
  have h0 : ((late L ℓ b e).state []).2 = b := rfl
  rw [h0, Process.mass_nil] at h1 h2
  refine (ENNReal.le_of_add_le_add_right (ENNReal.mul_ne_top hbt (measure_ne_top _ _)) h1).trans (h.trans (mul_le_mul_right ?_ _))
  calc _ ≤ (real L ℓ e).play μ σ N [] + b * μ Set.univ + e * μ Set.univ := by gcongr
    _ = _ := by ring
end Seen
end Practice
end Bamdp
#print axioms Bamdp.Practice.Seen.restart_seen
