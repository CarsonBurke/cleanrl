import Mathlib.Tactic
import Mathlib.MeasureTheory.Integral.Lebesgue.Countable
import Mathlib.MeasureTheory.Integral.Lebesgue.Add
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Data.Matrix.Mul

/-!
# Practice that helps other skills, by any amount

`BamdpBuild` lets a practice move its own line only. Here the state counts how often each act was practised, and what any act loses or shows, and what stopping with `x` loses, may depend on all
the counts. A plan may go on from any state it has saved.

* `every_act`: spend evenly on every act and on stopping (draw with chance as one over the expected loss). The rule loses at most (acts + 1) times what any plan loses, whatever the help.
* `by_parts`: if an act practises some of finitely many parts, (parts + 1) times, an act of `k` parts counted `1 + 1/2 + … + 1/k` times. The number of acts does not matter.
* `parts_and_facts`: what acts show may hang on a few numbers: at most `r` times can something new be shown. Then (parts + 2), and `r` more for acts whose outcome was not foretold.
* `shared`: the induction behind all three. `fair_exists`: the rule exists for finitely many acts and bounded losses.

**What is assumed** (`NoHarm`, `Seen`): with more practice no act loses more; with more practice the best way to stop is no worse; and what an act showed at a state is known to whoever has practised
every act more than that. Drop any one and the factor is gone. By hand, with acts `a`, `b`, and a plan that does `a`, stops and loses 1, while the rule may draw `b` first: (1) after `b` the act `a`
loses `L`; (2) after `b`, `a` no longer shows which of two worlds holds; (3) after `b` every stop loses `L`. In each the rule loses a share of `L`.

**Least price does not survive help** (by hand; computed in `benchmarks/bamdp_reference_v1/lift.py`, job 47267). One skill needs `k` practices that lose 1 each and is then free; another always loses `a`, and one
practice of it counts `s` for the first. If `k / N < a < s`, least price practises the first and loses `k`, where `a k / s` was enough: `s / a` times too much, for every `s > 0`. So no
constant hangs on `s` alone. Spending evenly stayed within 2 there.

What it does not say.
* The rule is given exact expectations under its belief, help included.
* The factor grows with the number of acts or parts.
* No claim that anything here is new.
-/

open MeasureTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace BuildShared

/-! ### One learner, many acts -/

/-- Acts `Z` move the state of one learner. What an act loses and shows, and what stopping with `x` loses, depend on the state and on the world. -/
structure School (Ω Z S O X : Type*) where
  start : S
  step : S → Z → S
  loss : Z → S → Ω → ℝ≥0∞
  shown : Z → S → Ω → O
  stop : X → S → Ω → ℝ≥0∞

/-- A plan: act from any state saved so far and go on by what is shown, or stop with `x` at any state saved so far. States are numbered from the newest. -/
inductive Plan (Z O X : Type*)
  | stop (i : ℕ) (x : X) : Plan Z O X
  | go (i : ℕ) (z : Z) (next : O → Plan Z O X) : Plan Z O X

section Core
variable {Ω Z S O X J : Type*} (G : School Ω Z S O X)

/-- The state after a history (newest act first) that always went on from the newest state. -/
def School.now : List (Z × O) → S
  | [] => G.start
  | e :: H => G.step (School.now H) e.1

/-- World `ω` agrees with the history. -/
def School.fits (ω : Ω) : List (Z × O) → Prop
  | [] => True
  | e :: H => School.fits ω H ∧ G.shown e.1 (G.now H) ω = e.2

/-- What a plan loses in world `ω` when the states `l` are saved, an act `z` at state `s` counted with weight `w z s`. -/
noncomputable def School.cost (w : Z → S → ℝ≥0∞) (ω : Ω) : Plan Z O X → List S → ℝ≥0∞
  | .stop i x, l => G.stop x (l.getD i G.start) ω
  | .go i z k, l => w z (l.getD i G.start) * G.loss z (l.getD i G.start) ω +
      School.cost w ω (k (G.shown z (l.getD i G.start) ω)) (G.step (l.getD i G.start) z :: l)

variable [MeasurableSpace Ω] (μ : Measure Ω)

/-- Expected loss of act `z` now, on the worlds that fit `H`. -/
noncomputable def School.act (H : List (Z × O)) (z : Z) : ℝ≥0∞ := ∫⁻ ω in {ω | G.fits ω H}, G.loss z (G.now H) ω ∂μ
/-- Expected loss of stopping now with `x`. -/
noncomputable def School.halt (H : List (Z × O)) (x : X) : ℝ≥0∞ := ∫⁻ ω in {ω | G.fits ω H}, G.stop x (G.now H) ω ∂μ

/-- Expected loss of stopping, or of the act picked for target `a`. -/
noncomputable def School.price (pick : List (Z × O) → J → Z) (g : List (Z × O) → X) (H : List (Z × O)) : Option J → ℝ≥0∞
  | none => G.halt μ H (g H)
  | some a => G.act μ H (pick H a)

variable [Fintype J]

/-- **The rule.** There are finitely many targets, and `serves H a z` says that act `z` serves target `a`. For each target take the act with least expected loss that serves it.
Between these acts and stopping draw with chance as one over the expected loss. -/
structure School.Fair (serves : List (Z × O) → J → Z → Prop) (p : List (Z × O) → Option J → ℝ≥0∞) (pick : List (Z × O) → J → Z) (g : List (Z × O) → X) : Prop where
  one : ∀ H, ∑ a, p H a = 1
  best : ∀ H x, G.halt μ H (g H) ≤ G.halt μ H x
  cheap : ∀ H a z, serves H a z → serves H a (pick H a) ∧ G.act μ H (pick H a) ≤ G.act μ H z
  same : ∀ H a b, p H a * G.price μ pick g H a ≤ p H b * G.price μ pick g H b

/-- Expected loss of the rule over at most `n` more acts. It always goes on from its newest state. -/
noncomputable def School.spend (p : List (Z × O) → Option J → ℝ≥0∞) (pick : List (Z × O) → J → Z) (g : List (Z × O) → X) : ℕ → List (Z × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => p H none * G.price μ pick g H none + ∑ a, p H (some a) * (G.price μ pick g H (some a) + ∑' o, School.spend p pick g n ((pick H a, o) :: H))

/-- What the bound needs. `ahead H s`: whoever has the history `H` is no worse off than at state `s`. `u H z s`: the weight with which
act `z` at state `s` may still be charged. Unless it is zero, some targets that `z` serves lower it, whichever act serves them, by at least 1 in all. -/
structure School.Covers (serves : List (Z × O) → J → Z → Prop) (ahead : List (Z × O) → S → Prop) (u : List (Z × O) → Z → S → ℝ≥0∞) : Prop where
  start : ∀ H, ahead H G.start
  keep : ∀ H e s, ahead H s → ahead (e :: H) s
  loss : ∀ H s z ω, ahead H s → G.fits ω H → G.loss z (G.now H) ω ≤ G.loss z s ω
  stop : ∀ H s x, ahead H s → ∃ x', ∀ ω, G.fits ω H → G.stop x' (G.now H) ω ≤ G.stop x s ω
  less : ∀ H e z s, u (e :: H) z s ≤ u H z s
  done : ∀ H z s, ahead H s → u H z s = 0 → ahead H (G.step s z) ∧ ∀ ω ω', G.fits ω H → G.fits ω' H → G.shown z s ω = G.shown z s ω'
  aim : ∀ H z s, ahead H s → u H z s ≠ 0 → ∃ δ : J → ℝ≥0∞, 1 ≤ ∑ a, δ a ∧ ∀ a, δ a ≠ 0 →
    δ a ≠ ⊤ ∧ δ a ≤ u H z s ∧ serves H a z ∧ ∀ z' o, serves H a z' → u ((z', o) :: H) z s + δ a ≤ u H z s

variable {G μ} [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]
  {serves : List (Z × O) → J → Z → Prop} {ahead : List (Z × O) → S → Prop} {u : List (Z × O) → Z → S → ℝ≥0∞}
  {p : List (Z × O) → Option J → ℝ≥0∞} {pick : List (Z × O) → J → Z} {g : List (Z × O) → X}

lemma fits_meas (hy : ∀ z s, Measurable (G.shown z s)) (H : List (Z × O)) : MeasurableSet {ω | G.fits ω H} := by
  induction H with
  | nil => exact MeasurableSet.univ
  | cons e H ih => exact ih.inter (hy _ _ (measurableSet_singleton e.2))

lemma split_outcome (hy : ∀ z s, Measurable (G.shown z s)) (H : List (Z × O)) (z : Z) (h : Ω → ℝ≥0∞) :
    ∑' o, ∫⁻ ω in {ω | G.fits ω ((z, o) :: H)}, h ω ∂μ = ∫⁻ ω in {ω | G.fits ω H}, h ω ∂μ := by
  rw [← lintegral_iUnion (fun o => fits_meas hy _)]
  · congr 2; ext ω; simp [School.fits]
  · intro o o' h; refine Set.disjoint_left.2 fun ω h1 h2 => h (h1.2.symm.trans h2.2)

lemma cost_mono {w w' : Z → S → ℝ≥0∞} (h : ∀ z s, w z s ≤ w' z s) (ω : Ω) : ∀ (T : Plan Z O X) (l : List S), G.cost w ω T l ≤ G.cost w' ω T l
  | .stop _ _, _ => le_rfl
  | .go i z k, l => add_le_add (mul_le_mul_left (by exact h _ _) _) (cost_mono h ω _ _)

omit [Countable O] [MeasurableSpace O] [MeasurableSingletonClass O] in
/-- If the options lower what a plan has left by `δ a F` each, `F` at least their price, and the `δ` sum to 1, the rule pays (targets + 1) times what is left. -/
lemma one_act (hp : G.Fair μ serves p pick g) {n : ℕ} {H : List (Z × O)} (R F : ℝ≥0∞) (δ : Option J → ℝ≥0∞) (W : J → ℝ≥0∞)
    (h1 : ∀ a, ∑' o, G.spend μ p pick g n ((pick H a, o) :: H) ≤ (Fintype.card J + 1) * W a) (h2 : ∀ a, W a + δ (some a) * F ≤ R)
    (h0 : δ none * F ≤ R) (h3 : 1 ≤ ∑ a, δ a) (h4 : ∀ a, δ a ≠ 0 → G.price μ pick g H a ≤ F) :
    G.spend μ p pick g (n + 1) H ≤ (Fintype.card J + 1) * R := by
  set K : ℝ≥0∞ := (Fintype.card J : ℝ≥0∞) + 1 with hK
  set P := p H none * G.price μ pick g H none
  have h5 : ∑ a, p H a * G.price μ pick g H a ≤ K * P := by
    refine (Finset.sum_le_card_nsmul _ _ _ fun a _ => hp.same H a none).trans ?_
    rw [nsmul_eq_mul, Finset.card_univ, Fintype.card_option, Nat.cast_add, Nat.cast_one]
  have h6 : P ≤ ∑ a, p H a * (δ a * F) := by
    calc P ≤ (∑ a, δ a) * P := le_mul_of_one_le_left zero_le h3
      _ = ∑ a, δ a * P := Finset.sum_mul _ _ _
      _ ≤ _ := Finset.sum_le_sum fun a _ => by
        by_cases h : δ a = 0
        · simp [h]
        · calc δ a * P ≤ δ a * (p H a * F) := mul_le_mul_right ((hp.same H none a).trans (mul_le_mul_right (h4 a h) _)) _
            _ = _ := by ring
  have h7 : P + ∑ a, p H (some a) * W a ≤ R := by
    refine (add_le_add_left h6 _).trans ?_
    rw [Fintype.sum_option, add_assoc, ← Finset.sum_add_distrib]
    calc _ ≤ p H none * R + ∑ a, p H (some a) * R := add_le_add (mul_le_mul_right h0 _) (Finset.sum_le_sum fun a _ => by
            rw [← mul_add, add_comm]; exact mul_le_mul_right (h2 a) _)
      _ = R := by rw [← Fintype.sum_option (fun a => p H a * R), ← Finset.sum_mul, hp.one, one_mul]
  calc G.spend μ p pick g (n + 1) H = ∑ a, p H a * G.price μ pick g H a + ∑ a, p H (some a) * ∑' o, G.spend μ p pick g n ((pick H a, o) :: H) := by
        rw [School.spend, Fintype.sum_option, add_assoc, ← Finset.sum_add_distrib]; simp only [mul_add]
    _ ≤ K * P + ∑ a, p H (some a) * (K * W a) := add_le_add h5 (Finset.sum_le_sum fun a _ => mul_le_mul_right (h1 a) _)
    _ = K * (P + ∑ a, p H (some a) * W a) := by
        rw [mul_add, Finset.mul_sum]; congr 1; exact Finset.sum_congr rfl fun a _ => by ring
    _ ≤ K * R := mul_le_mul_right h7 _

omit [Countable O] [MeasurableSpace O] [MeasurableSingletonClass O] in
/-- The case that stopping costs no more than what is left. -/
lemma one_stop (hp : G.Fair μ serves p pick g) {n : ℕ} {H : List (Z × O)} (R : ℝ≥0∞)
    (h1 : ∀ a, ∑' o, G.spend μ p pick g n ((pick H a, o) :: H) ≤ (Fintype.card J + 1) * R) (h : G.halt μ H (g H) ≤ R) :
    G.spend μ p pick g (n + 1) H ≤ (Fintype.card J + 1) * R := by
  refine one_act hp R R (fun a => if a = none then 1 else 0) (fun _ => R) h1 (fun a => by simp) (by simp) (by simp) fun a ha => ?_
  obtain rfl : a = none := by by_contra h; simp [h] at ha
  exact h

lemma spend_le (hy : ∀ z s, Measurable (G.shown z s)) (hf : ∀ z s, Measurable (G.loss z s)) (hc : G.Covers serves ahead u) (hp : G.Fair μ serves p pick g) :
    ∀ n (T : Plan Z O X) H l, (∀ s ∈ l, ahead H s) →
      G.spend μ p pick g n H ≤ (Fintype.card J + 1) * ∫⁻ ω in {ω | G.fits ω H}, G.cost (u H) ω T l ∂μ := by
  intro n
  induction n with
  | zero => intro T H l _; simp [School.spend]
  | succ n ih =>
    intro T
    have keep : ∀ (T : Plan Z O X) H l, (∀ s ∈ l, ahead H s) → ∀ a,
        ∑' o, G.spend μ p pick g n ((pick H a, o) :: H) ≤ (Fintype.card J + 1) * ∫⁻ ω in {ω | G.fits ω H}, G.cost (u H) ω T l ∂μ := by
      intro T H l hl a
      rw [← split_outcome hy H (pick H a), ← ENNReal.tsum_mul_left]
      exact tsum_le_tsum fun o => (ih T _ l fun s hs => hc.keep _ _ _ (hl s hs)).trans
        (mul_le_mul_right (lintegral_mono fun ω => cost_mono (hc.less H _) ω T l) _)
    have saved : ∀ H (l : List S) i, (∀ s ∈ l, ahead H s) → ahead H (l.getD i G.start) := by
      intro H l i hl
      rw [List.getD_eq_getElem?_getD]
      cases h : l[i]? with
      | none => exact hc.start H
      | some s => exact hl s (List.mem_of_getElem? h)
    induction T with
    | stop i x =>
      intro H l hl
      obtain ⟨x', hx⟩ := hc.stop H _ x (saved H l i hl)
      exact one_stop hp _ (keep _ H l hl) ((hp.best H x').trans (setLIntegral_mono' (fits_meas hy H) fun ω hω => hx ω hω))
    | go i z k ihT =>
      intro H l hl
      set s := l.getD i G.start with hs
      have hs' := saved H l i hl
      by_cases hu : u H z s = 0
      · -- the history knows what this act shows and has what it builds
        obtain ⟨h1, h2⟩ := hc.done H z s hs' hu
        by_cases hne : ∃ ω₀, G.fits ω₀ H
        · obtain ⟨ω₀, h0⟩ := hne
          refine (ihT (G.shown z s ω₀) H (G.step s z :: l) fun t ht => ?_).trans (mul_le_mul_right ?_ _)
          · rcases List.mem_cons.1 ht with rfl | ht
            exacts [h1, hl t ht]
          · refine setLIntegral_mono' (fits_meas hy H) fun ω hω => ?_
            rw [School.cost, ← hs, h2 ω₀ ω h0 hω]; exact le_add_self
        · have he : {ω | G.fits ω H} = ∅ := Set.eq_empty_of_forall_notMem fun ω h => hne ⟨ω, h⟩
          refine one_stop hp _ (keep (.go i z k) H l hl) ?_
          simp [School.halt, he]
      · obtain ⟨δ, h1, h2⟩ := hc.aim H z s hs' hu
        set F := ∫⁻ ω in {ω | G.fits ω H}, G.loss z s ω ∂μ with hF
        set R := ∫⁻ ω in {ω | G.fits ω H}, G.cost (u H) ω (.go i z k) l ∂μ with hR
        set R' : J → ℝ≥0∞ := fun a => ∫⁻ ω in {ω | G.fits ω H}, ((u H z s - δ a) * G.loss z s ω + G.cost (u H) ω (k (G.shown z s ω)) (G.step s z :: l)) ∂μ with hR'
        have h5 : ∀ a, δ a ≠ 0 → R' a + δ a * F = R := fun a ha => by
          obtain ⟨h6, h9, h7, h8⟩ := h2 a ha
          rw [add_comm, hF, hR, ← lintegral_const_mul _ (hf _ _), ← lintegral_add_left ((hf _ _).const_mul _)]
          refine lintegral_congr fun ω => ?_
          rw [School.cost, ← hs, ← add_assoc, ← add_mul, add_tsub_cancel_of_le h9]
        refine one_act hp R F (fun a => a.elim 0 δ) (fun a => if δ a = 0 then R else R' a) (fun a => ?_) (fun a => ?_) (by simp) (by simpa [Fintype.sum_option] using h1) (fun a ha => ?_)
        · by_cases ha : δ a = 0
          · rw [ite_eq_left ha]; exact keep _ H l hl a
          · obtain ⟨h6, -, h7, h8⟩ := h2 a ha
            rw [ite_eq_right ha]
            change _ ≤ _ * ∫⁻ ω in {ω | G.fits ω H}, ((u H z s - δ a) * G.loss z s ω + G.cost (u H) ω (k (G.shown z s ω)) (G.step s z :: l)) ∂μ
            rw [← split_outcome hy H (pick H a), ← ENNReal.tsum_mul_left]
            refine tsum_le_tsum fun o => (ih (.go i z k) ((pick H a, o) :: H) l fun t ht => hc.keep _ _ _ (hl t ht)).trans
              (mul_le_mul_right (lintegral_mono fun ω => ?_) _)
            simp only [School.cost, ← hs]
            exact add_le_add (mul_le_mul_left (ENNReal.le_sub_of_add_le_right h6 (h8 _ o (hp.cheap H a z h7).1)) _) (cost_mono (hc.less H _) ω _ _)
        · by_cases ha : δ a = 0
          · simp [ha]
          · simp only [ha, ite_false, Option.elim]; exact (h5 a ha).le
        · cases a with
          | none => simp at ha
          | some a =>
            exact (hp.cheap H a z (h2 a ha).2.2.1).2.trans (setLIntegral_mono' (fits_meas hy H) fun ω hω => hc.loss H s z ω hs' hω)

/-- **The general bound.** The rule loses at most (targets + 1) times what any plan loses, an act `z` at state `s` counted
with weight `u [] z s`. -/
theorem shared (hy : ∀ z s, Measurable (G.shown z s)) (hf : ∀ z s, Measurable (G.loss z s)) (hc : G.Covers serves ahead u) (hp : G.Fair μ serves p pick g) (n : ℕ)
    (T : Plan Z O X) : G.spend μ p pick g n [] ≤ (Fintype.card J + 1) * ∫⁻ ω, G.cost (u []) ω T [] ∂μ := by
  simpa [School.fits] using spend_le hy hf hc hp n T [] [] (by simp)

/-- The rule exists for finitely many acts and ways to stop and bounded losses. The number of acts is not in the bound. -/
theorem fair_exists [Finite Z] [Nonempty Z] [Finite X] [Nonempty X] [IsFiniteMeasure μ] {B : ℝ≥0∞} (hB : B ≠ ⊤) (hf : ∀ z s ω, G.loss z s ω ≤ B)
    (hρ : ∀ x s ω, G.stop x s ω ≤ B) (serves : List (Z × O) → J → Z → Prop) : ∃ p pick g, G.Fair μ serves p pick g := by
  have hint : ∀ (h : Ω → ℝ≥0∞) (A : Set Ω), (∀ ω, h ω ≤ B) → ∫⁻ ω in A, h ω ∂μ ≠ ⊤ := fun h A hh =>
    ((lintegral_mono hh).trans_lt (by rw [lintegral_const]; exact ENNReal.mul_lt_top hB.lt_top (measure_lt_top _ _))).ne
  choose g hg using fun H => Finite.exists_min fun x => G.halt μ H x
  have hpick : ∀ H a, ∃ z, ∀ z', serves H a z' → serves H a z ∧ G.act μ H z ≤ G.act μ H z' := fun H a => by
    by_cases h : ∃ z, serves H a z
    · obtain ⟨z, h1, h2⟩ := Set.exists_min_image {z | serves H a z} (G.act μ H) (Set.toFinite _) h
      exact ⟨z, fun z' h' => ⟨h1, h2 z' h'⟩⟩
    · exact ⟨Classical.arbitrary Z, fun z' h' => absurd ⟨z', h'⟩ h⟩
  choose pick hpick using hpick
  have key : ∀ L : Option J → ℝ≥0∞, (∀ a, L a ≠ ⊤) → ∃ q : Option J → ℝ≥0∞, ∑ a, q a = 1 ∧ ∀ a b, q a * L a ≤ q b * L b := by
    intro L hL
    by_cases h0 : ∃ a, L a = 0
    · obtain ⟨a, ha⟩ := h0
      refine ⟨fun b => if b = a then 1 else 0, by simp, fun b c => ?_⟩
      by_cases hb : b = a
      · subst hb; simp [ha]
      · simp [hb]
    · push Not at h0
      have h1 : ∑ a, (L a)⁻¹ ≠ 0 := fun h => ENNReal.inv_ne_zero.2 (hL none) (Finset.sum_eq_zero_iff.1 h none (Finset.mem_univ _))
      have h2 : ∑ a, (L a)⁻¹ ≠ ⊤ := ENNReal.sum_ne_top.2 fun a _ => ENNReal.inv_ne_top.2 (h0 a)
      refine ⟨fun a => (L a)⁻¹ * (∑ b, (L b)⁻¹)⁻¹, by rw [← Finset.sum_mul, ENNReal.mul_inv_cancel h1 h2], fun a b => le_of_eq ?_⟩
      rw [mul_right_comm, mul_right_comm (L b)⁻¹, ENNReal.inv_mul_cancel (h0 a) (hL a), ENNReal.inv_mul_cancel (h0 b) (hL b)]
  choose p h1 h2 using fun H => key (G.price μ pick g H) fun a => by
    cases a with
    | none => exact hint _ _ (hρ _ _)
    | some i => exact hint _ _ (hf _ _)
  exact ⟨p, pick, g, h1, hg, fun H a z hz => hpick H a z hz, h2⟩

end Core

/-! ### Parts: an act practises some of finitely many parts -/

/-- `1 + 1/2 + … + 1/n`. -/
noncomputable def harm (n : ℕ) : ℝ≥0∞ := ∑ i ∈ Finset.range n, ((i : ℝ≥0∞) + 1)⁻¹

lemma harm_mono {m n : ℕ} (h : m ≤ n) : harm m ≤ harm n := Finset.sum_le_sum_of_subset (Finset.range_mono h)

lemma harm_drop {m n : ℕ} (h : m < n) : harm m + (n : ℝ≥0∞)⁻¹ ≤ harm n := by
  obtain ⟨n, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  rw [harm, harm, Finset.sum_range_succ, Nat.cast_add, Nat.cast_one]
  exact add_le_add_left (harm_mono (Nat.lt_succ_iff.1 h)) _

lemma harm_ne {n : ℕ} (h : n ≠ 0) : harm n ≠ 0 := fun h0 => by
  have := harm_drop (Nat.pos_of_ne_zero h)
  rw [h0, nonpos_iff_eq_zero, add_eq_zero] at this
  exact ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top n) this.2

section Parts
variable {Ω Z O X P : Type*} [Fintype P] (A : Z → Finset P)

/-- The state counts how often each part was practised; act `z` practises the parts `A z`. Practice never harms: with more practice of every part no act loses more
and the best way to stop is no worse. -/
structure NoHarm (G : School Ω Z (P → ℕ) O X) : Prop where
  start : G.start = 0
  step : ∀ s z j, G.step s z j = s j + if j ∈ A z then 1 else 0
  loss : ∀ s t z ω, s ≤ t → G.loss z t ω ≤ G.loss z s ω
  stop : ∀ s t x, s ≤ t → ∃ x', ∀ ω, G.stop x' t ω ≤ G.stop x s ω

/-- Every world that fits the history shows the same at act `z` in state `s`. -/
def Foretold (G : School Ω Z (P → ℕ) O X) (H : List (Z × O)) (z : Z) (s : P → ℕ) : Prop := ∀ ω ω', G.fits ω H → G.fits ω' H → G.shown z s ω = G.shown z s ω'

/-- Whoever has more practice of every part than act `z` at state `s` gives has seen what that act shows. -/
def Seen (G : School Ω Z (P → ℕ) O X) : Prop := ∀ H z s, G.step s z ≤ G.now H → Foretold G H z s

/-- The parts of `z` that the history has practised no more than `s` has. -/
noncomputable def lacks (G : School Ω Z (P → ℕ) O X) (H : List (Z × O)) (z : Z) (s : P → ℕ) : Finset P := (A z).filter fun j => G.now H j ≤ s j

variable {A} {G : School Ω Z (P → ℕ) O X}

lemma now_mono (hG : NoHarm A G) (H : List (Z × O)) (e : Z × O) : G.now H ≤ G.now (e :: H) := fun j => by rw [School.now, hG.step]; exact Nat.le_add_right _ _

lemma lacks_anti (hG : NoHarm A G) (H : List (Z × O)) (e : Z × O) (z : Z) (s : P → ℕ) : lacks A G (e :: H) z s ⊆ lacks A G H z s :=
  Finset.monotone_filter_right _ fun j _ hj => (now_mono hG H e j).trans hj

lemma lacks_drop (hG : NoHarm A G) {H : List (Z × O)} {z z' : Z} {s : P → ℕ} (o : O) (hs : s ≤ G.now H) {j : P} (hj : j ∈ lacks A G H z s) (h' : j ∈ A z') :
    (lacks A G ((z', o) :: H) z s).card < (lacks A G H z s).card := by
  refine Finset.card_lt_card ((Finset.ssubset_iff_of_subset (lacks_anti hG H _ z s)).2 ⟨j, hj, fun h => ?_⟩)
  have := (Finset.mem_filter.1 h).2
  rw [School.now, hG.step, ite_eq_left h'] at this
  have h1 : s j ≤ G.now H j := hs j
  have h2 : G.now H j + 1 ≤ s j := this
  omega

lemma lacks_none (hG : NoHarm A G) {H : List (Z × O)} {z : Z} {s : P → ℕ} (hs : s ≤ G.now H) (h : (lacks A G H z s).card = 0) : G.step s z ≤ G.now H := fun j => by
  rw [hG.step]
  by_cases hj : j ∈ A z
  · rw [ite_eq_left hj]
    by_contra h1
    have h2 : s j ≤ G.now H j := hs j
    have : j ∈ lacks A G H z s := Finset.mem_filter.2 ⟨hj, by have h3 : ¬ (s j + 1 ≤ G.now H j) := h1; omega⟩
    rw [Finset.card_eq_zero.1 h] at this; simp at this
  · rw [ite_eq_right hj]; exact hs j

/-- The parts that are lacking share the weight. -/
noncomputable def split (B : Finset P) (j : P) : ℝ≥0∞ := if j ∈ B then (B.card : ℝ≥0∞)⁻¹ else 0

lemma split_sum {B : Finset P} (h : B.card ≠ 0) : ∑ j, split B j = 1 := by
  simp only [split]
  rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul, ENNReal.mul_inv_cancel (by exact_mod_cast h) (ENNReal.natCast_ne_top _)]

lemma split_mem {B : Finset P} {j : P} (h : split B j ≠ 0) : j ∈ B := by by_contra h1; simp [split, h1] at h

lemma split_drop (hG : NoHarm A G) {H : List (Z × O)} {z z' : Z} {s : P → ℕ} (o : O) (hs : s ≤ G.now H) {j : P} (hj : split (lacks A G H z s) j ≠ 0) (h' : j ∈ A z') :
    harm (lacks A G ((z', o) :: H) z s).card + split (lacks A G H z s) j ≤ harm (lacks A G H z s).card := by
  have := split_mem hj
  rw [split, ite_eq_left this]; exact harm_drop (lacks_drop hG o hs this h')

lemma split_fin {B : Finset P} {j : P} (h : split B j ≠ 0) : split B j ≠ ⊤ ∧ split B j ≤ harm B.card := by
  have h1 := split_mem h
  have h2 := Finset.card_pos.2 ⟨j, h1⟩
  rw [split, ite_eq_left h1]
  exact ⟨ENNReal.inv_ne_top.2 (by exact_mod_cast h2.ne'), le_add_self.trans (harm_drop h2)⟩

variable [MeasurableSpace Ω] {μ : Measure Ω} [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

/-- **As many targets as parts.** The rule draws among the cheapest act for each part, and stopping. It loses at most (parts + 1) times what any plan loses,
an act that practises `k` parts at once counted `1 + 1/2 + … + 1/k` times. The number of acts does not matter. -/
theorem by_parts {p : List (Z × O) → Option P → ℝ≥0∞} {pick : List (Z × O) → P → Z} {g : List (Z × O) → X} (hG : NoHarm A G) (hS : Seen G)
    (hy : ∀ z s, Measurable (G.shown z s)) (hf : ∀ z s, Measurable (G.loss z s)) (hp : G.Fair μ (fun _ j z => j ∈ A z) p pick g) (n : ℕ) (T : Plan Z O X) :
    G.spend μ p pick g n [] ≤ (Fintype.card P + 1) * ∫⁻ ω, G.cost (fun z _ => harm (A z).card) ω T [] ∂μ := by
  have hc : G.Covers (fun _ j z => j ∈ A z) (fun H s => s ≤ G.now H) (fun H z s => harm (lacks A G H z s).card) := by
    refine ⟨fun H => by rw [hG.start]; exact fun j => Nat.zero_le _, fun H e s h => h.trans (now_mono hG H e), fun H s z ω h _ => hG.loss _ _ _ _ h,
      fun H s x h => (hG.stop _ _ x h).imp fun x' hx ω _ => hx ω, fun H e z s => harm_mono (Finset.card_le_card (lacks_anti hG H e z s)), fun H z s h h0 => ?_, fun H z s h h0 => ?_⟩
    · have := lacks_none hG h (by by_contra h1; exact harm_ne h1 h0)
      exact ⟨this, hS H z s this⟩
    · refine ⟨split (lacks A G H z s), (split_sum fun h1 => h0 (by simp [h1, harm])).ge, fun j hj => ⟨(split_fin hj).1, (split_fin hj).2, (Finset.mem_filter.1 (split_mem hj)).1, fun z' o h' => split_drop hG o h hj h'⟩⟩
  refine (shared hy hf hc hp n T).trans (mul_le_mul_right (lintegral_mono fun ω => cost_mono (fun z s => harm_mono (Finset.card_filter_le _ _)) ω T []) _)

/-- **Practice that moves every line.** The state is how often each act was practised, in any order, and everything may depend on all of it. If practice never harms and
whoever has practised more has seen what was to be seen with less, the rule that spends equally on every act and on stopping loses at most (acts + 1) times what any plan loses. -/
theorem every_act [Fintype Z] {G : School Ω Z (Z → ℕ) O X} {p : List (Z × O) → Option Z → ℝ≥0∞} {pick : List (Z × O) → Z → Z} {g : List (Z × O) → X}
    (hG : NoHarm (fun z => {z}) G) (hS : Seen G) (hy : ∀ z s, Measurable (G.shown z s)) (hf : ∀ z s, Measurable (G.loss z s))
    (hp : G.Fair μ (fun _ j z => j ∈ ({z} : Finset Z)) p pick g) (n : ℕ) (T : Plan Z O X) :
    G.spend μ p pick g n [] ≤ (Fintype.card Z + 1) * ∫⁻ ω, G.cost (fun _ _ => 1) ω T [] ∂μ := by
  refine (by_parts hG hS hy hf hp n T).trans (mul_le_mul_right (lintegral_mono fun ω => cost_mono (fun z s => ?_) ω T []) _)
  simp [harm]

/-! ### Facts: what acts show hangs on a few numbers -/

/-- `r H` bounds how many more times something new can be shown. If a state no better than the present one would show something not foretold at act `z`,
that act shows something new now. -/
structure Facts (G : School Ω Z (P → ℕ) O X) (r : List (Z × O) → ℕ) (novel : List (Z × O) → Z → Prop) : Prop where
  less : ∀ H e, r (e :: H) ≤ r H
  learn : ∀ H z o, novel H z → r ((z, o) :: H) < r H
  tell : ∀ H z s, s ≤ G.now H → ¬ Foretold G H z s → novel H z

/-- **Parts and facts.** Besides the cheapest act for each part the rule has one more option, the cheapest act that shows something new. It loses at most (parts + 2) times
what any plan loses, an act counted `1 + 1/2 + … + 1/k` times for the `k` parts it practises, and `r []` times more if what it shows is not foretold at the start. -/
theorem parts_and_facts {r : List (Z × O) → ℕ} {novel : List (Z × O) → Z → Prop} {p : List (Z × O) → Option (Option P) → ℝ≥0∞} {pick : List (Z × O) → Option P → Z}
    {g : List (Z × O) → X} (hG : NoHarm A G) (hr : Facts G r novel) (hy : ∀ z s, Measurable (G.shown z s)) (hf : ∀ z s, Measurable (G.loss z s))
    (hp : G.Fair μ (fun H a z => a.elim (novel H z) fun j => j ∈ A z) p pick g) (n : ℕ) (T : Plan Z O X) :
    G.spend μ p pick g n [] ≤ (Fintype.card P + 2) * ∫⁻ ω, G.cost (fun z s => harm (A z).card + if Foretold G [] z s then 0 else (r [] : ℝ≥0∞)) ω T [] ∂μ := by
  have hF : ∀ H e z s, Foretold G H z s → Foretold G (e :: H) z s := fun H e z s h ω ω' h1 h2 => h ω ω' h1.1 h2.1
  have hw : ∀ H e z s, (if Foretold G (e :: H) z s then 0 else (r (e :: H) : ℝ≥0∞)) ≤ if Foretold G H z s then 0 else (r H : ℝ≥0∞) := fun H e z s => by
    split_ifs with h1 h2 h2
    · exact le_rfl
    · exact zero_le
    · exact absurd (hF H e z s h2) h1
    · exact_mod_cast hr.less H e
  have hc : G.Covers (fun H (a : Option P) z => a.elim (novel H z) fun j => j ∈ A z) (fun H s => s ≤ G.now H)
      (fun H z s => harm (lacks A G H z s).card + if Foretold G H z s then 0 else (r H : ℝ≥0∞)) := by
    refine ⟨fun H => by rw [hG.start]; exact fun j => Nat.zero_le _, fun H e s h => h.trans (now_mono hG H e), fun H s z ω h _ => hG.loss _ _ _ _ h,
      fun H s x h => (hG.stop _ _ x h).imp fun x' hx ω _ => hx ω, fun H e z s => add_le_add (harm_mono (Finset.card_le_card (lacks_anti hG H e z s))) (hw H e z s), fun H z s h h0 => ?_, fun H z s h h0 => ?_⟩
    · obtain ⟨h1, h2⟩ := add_eq_zero.1 h0
      refine ⟨lacks_none hG h (by by_contra h3; exact harm_ne h3 h1), ?_⟩
      by_contra h3
      change ¬ Foretold G H z s at h3
      rw [ite_eq_right h3] at h2
      have h4 := hr.tell H z s h h3
      simp only [Foretold, not_forall] at h3
      obtain ⟨ω, -⟩ := h3
      have := hr.learn H z (G.shown z s ω) h4
      have h5 : r H = 0 := by exact_mod_cast h2
      omega
    · by_cases h1 : (lacks A G H z s).card = 0
      · have h2 : ¬ Foretold G H z s := fun h2 => h0 (by simp [h1, harm, h2])
        have h3 := hr.tell H z s h h2
        simp only [ite_eq_right h2]
        have h6 : r H ≠ 0 := fun h6 => h0 (by simp [h1, harm, h6])
        refine ⟨fun a => a.elim 1 fun _ => 0, by simp [Fintype.sum_option], fun a ha => ?_⟩
        cases a with
        | some j => simp at ha
        | none =>
          refine ⟨by simp, le_add_self.trans' (by simp only [Option.elim]; exact_mod_cast Nat.one_le_iff_ne_zero.2 h6), h3, fun z' o h' => ?_⟩
          rw [add_assoc]
          refine add_le_add (harm_mono (Finset.card_le_card (lacks_anti hG H _ z s))) ?_
          have h7 := hr.learn H z' o h'
          simp only [Option.elim]
          split_ifs
          · rw [zero_add]; exact_mod_cast Nat.one_le_iff_ne_zero.2 h6
          · exact_mod_cast h7
      · refine ⟨fun a => a.elim 0 (split (lacks A G H z s)), by simp [Fintype.sum_option, split_sum h1], fun a ha => ?_⟩
        cases a with
        | none => simp at ha
        | some j =>
          refine ⟨(split_fin ha).1, (split_fin ha).2.trans le_self_add, (Finset.mem_filter.1 (split_mem ha)).1, fun z' o h' => ?_⟩
          rw [add_right_comm]
          exact add_le_add (split_drop hG o h ha h') (hw H _ z s)
  have h := shared hy hf hc hp n T
  rw [Fintype.card_option, Nat.cast_add, Nat.cast_one, add_assoc, one_add_one_eq_two] at h
  exact h.trans (mul_le_mul_right (lintegral_mono fun ω => cost_mono (fun z s => add_le_add_left (harm_mono (Finset.card_filter_le _ _)) _) ω T []) _)

end Parts

end BuildShared
end Bamdp

#print axioms Bamdp.BuildShared.shared
#print axioms Bamdp.BuildShared.fair_exists
#print axioms Bamdp.BuildShared.by_parts
#print axioms Bamdp.BuildShared.every_act
#print axioms Bamdp.BuildShared.parts_and_facts
