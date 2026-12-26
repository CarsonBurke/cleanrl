import BamdpPace


/-!
# A key made of what was read: can it hold the Bayes claim, does the one error press for it, and weights that learn

**It can hold it.**
* `holds`: in the life of `Pace.key_must_know` a first memory with the one write along the doubt is read at the act, and the reading `(1, tried, pay)` is the key of the second claim, once plain and once times the acts left. With fixed weights that is the Bayes claim of each act, exactly.
* `own_key`: doubt needs no organ of its own. If each write also writes how its key leans on `u`, then what the memory still gets wrong of `u` is `P u`, the doubt along `u` as the write uses it.
* `cross_doubt`: belief and doubt along the keys that can be asked aren't enough. How the doubt along one leans on the other has to be read too.
* `claim_off`: for Gaussian unknowns the claim is a function of belief and whole doubt; a belief read wrong by `δ` along the keys moves the claim for `n` acts by at most `n δ`.

**The one error presses for it, once things are tried.**
* `errors_least`: on any record the errors a learner makes on its way, each measured by its foretold size, are the least over fixed weights of distance from the start and errors left.
* `pressure`: so a key that also shows what is known never does worse by them, however high the start, and does the same as long as nothing it shows has differed.
* `counts`: the gain is `u s / (u + s) d²`, with `u` acts lived before the first try of their unknown, `s` after, and `d` how far what came of them differs. That is at most `d²` for each of the `u`, however long the life.
* `coming_down`: with a high start the gain is that, over `v`, less what it costs to come down and to learn the difference.
* `hidden`: what showing is worth in pay for one unknown.
* `surprise`: from life to life the error presses the other way. To find out is to be surprised, and a life that never tries has no error. What came has to be held fixed when the claim is written.

**Weights learn too.**
* `apart`: at a stage like none before, claim and doubt are as at the start.
* `must_be_brought`: that one will get better at using what one finds can't be read off one's own life before one has. Any learner pays for it where it never comes, or misses it where it does.

What it does not say.
* `holds` is for one life with a noise-free unknown and two acts or more to come after this one. For Gaussian unknowns the Bayes claim isn't linear in belief and doubt; that a second layer comes near it is not proved.
* `claim` takes acts whose keys are the same at all times, and a surprise of any one shape `μ`; that it is the Bayes value for Gaussian unknowns isn't proved here.
* `pressure` compares two learners on the same record with the same targets. Learners that make their own targets and acts live different records. `errors` divides by the foretold size, which is larger for the key that shows more. And it says that the error falls, not that a gradient finds the key.
* Not new: the identity of `errors_least` (Vovk, Azoury and Warmuth; `Belief.bayes_step` summed, also `BamdpFar.met`), variance between groups, belief states, lower bounds from two worlds alike till `k`, and that the mean square of a one-step error holds the variance of what comes, so that making it small along both claims is biased (Baird's residual gradient, double sampling; Geist and Pietquin for Kalman TD).
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Stack
open Finset Latent Pace LifeList Matrix MeasureTheory

/-! ### What a first reading has to show -/

section Holds

/-- The key of an act: one place for each act. -/
def at' (a : Bool) : Bool → ℝ := Pi.single a 1

/-- A first memory without noise, started at 0 with doubt 1: its doubt, what a constant 1 written with every act has left, and what the pay has left. All by the one write along the doubt. -/
noncomputable def first (r : Bool → Bool → ℝ) : List (Bool × Bool) → Matrix Bool Bool ℝ × (Bool → ℝ) × (Bool → ℝ)
  | [] => (1, 0, 0)
  | (a, o) :: h =>
    let g := Belief.gain 0 (first r h).1 (at' a)
    (Belief.stepP 0 (at' a) (first r h).1, (first r h).2.1 + (1 - at' a ⬝ᵥ (first r h).2.1) • g, (first r h).2.2 + (r a o - at' a ⬝ᵥ (first r h).2.2) • g)

/-- What is read there about the act that isn't known. -/
noncomputable def reading (h : List (Bool × Bool)) : Fin 3 → ℝ := ![1, (first (tilted.r []) h).2.1 true, (first (tilted.r []) h).2.2 true]

/-- Can this record come about in `tilted`? -/
def Can : List (Bool × Bool) → Prop
  | [] => True
  | (a, o) :: h => tilted.q h a o ≠ 0 ∧ Can h

lemma first_reads : ∀ h, Can h → let f := first (tilted.r []) h
    f.1 true false = 0 ∧ f.1 false true = 0 ∧ f.1 true true = 1 - f.2.1 true ∧ reading h = match saw h with | none => ![1, 0, 0] | some true => ![1, 1, 1] | some false => ![1, 1, 0]
  | [], _ => by simp [first, reading, saw]
  | (a, o) :: h, hh => by
    obtain ⟨hq, hh⟩ := hh
    obtain ⟨h1, h2, h3, h4⟩ := first_reads h hh
    have r0 := congrFun h4 1
    have r1 := congrFun h4 2
    set f := first (tilted.r []) h with hf
    have e : first (tilted.r []) ((a, o) :: h) = (Belief.stepP 0 (at' a) f.1, f.2.1 + (1 - at' a ⬝ᵥ f.2.1) • Belief.gain 0 f.1 (at' a), f.2.2 + (tilted.r [] a o - at' a ⬝ᵥ f.2.2) • Belief.gain 0 f.1 (at' a)) := rfl
    have r2 : f.2.1 true = reading h 1 := rfl
    have r3 : f.2.2 true = reading h 2 := rfl
    cases a
    · have g : Belief.gain 0 f.1 (at' false) true = 0 := by simp [Belief.gain, at', h1]
      refine ⟨?_, ?_, ?_, ?_⟩
      · rw [e]; simp [step_sub, vecMulVec_apply, g, h1]
      · rw [e]; simp [step_sub, vecMulVec_apply, at', h2]
      · rw [e]; simp [step_sub, vecMulVec_apply, g, h3]
      · rw [show saw ((false, o) :: h) = saw h from rfl, ← h4, reading, e, reading]; simp [g, ← hf]
    · have g1 : Belief.gain 0 f.1 (at' true) = fun i => (1 - f.2.1 true)⁻¹ * f.1 i true := by
        ext i; simp [Belief.gain, Belief.spread, at', h3]
      have g2 : Belief.gain 0 f.1 (at' true) false = 0 := by rw [g1]; simp [h2]
      have u : ∀ x : Bool → ℝ, at' true ⬝ᵥ x = x true := fun x => by simp [at']
      have p1 : (at' true ᵥ* f.1) true = 1 - f.2.1 true := by simp [at', h3]
      have p2 : (at' true ᵥ* f.1) false = 0 := by simp [at', h1]
      rcases hs : saw h with _ | b
      · rw [hs] at r0 r1; simp at r0 r1
        rw [r0] at r2; rw [r1] at r3
        rw [r2] at h3 p1 g1
        have g3 : Belief.gain 0 f.1 (at' true) true = 1 := by rw [g1]; simp [h3]
        refine ⟨?_, ?_, ?_, ?_⟩
        · rw [e]; simp [step_sub, vecMulVec_apply, p2, h1]
        · rw [e]; simp [step_sub, vecMulVec_apply, g2, h2]
        · rw [e]; simp [step_sub, vecMulVec_apply, g3, h3, p1, u, r2]
        · rw [reading, e]; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, u, r2, r3, g3]
          cases o <;> simp [saw, tilted]
      · have hb : o = b := by by_contra hne; exact hq (by simp [tilted, tryout, hs, hne])
        subst hb
        rw [hs] at r0 r1
        have c1 : f.2.1 true = 1 := by rw [r2, r0]; cases o <;> rfl
        rw [c1] at h3 p1 g1
        have g3 : Belief.gain 0 f.1 (at' true) true = 0 := by rw [g1]; simp
        refine ⟨?_, ?_, ?_, ?_⟩
        · rw [e]; simp [step_sub, vecMulVec_apply, p2, h1]
        · rw [e]; simp [step_sub, vecMulVec_apply, g2, h2]
        · rw [e]; simp [step_sub, vecMulVec_apply, g3, h3, c1]
        · rw [show saw ((true, o) :: h) = some o from rfl]
          rw [hs] at h4
          rw [← h4, reading, e, reading]; simp [g3, ← hf]

/-- **A claim made of what a first memory read is the Bayes claim**, exactly, in the life of `Pace.key_must_know`, where no claim at a fixed key would do. The second key is the reading, once plain and once times the acts left; its weights `W` are fixed. The constant that is written with the pay is needed: with the pay alone an act not tried and one that was bad read the same. -/
theorem holds : (∃ W : Bool → Fin 2 → Fin 3 → ℝ, ∀ n h, Can h → ∀ a, tilted.next h a (tilted.best (n + 2)) = ∑ i, ∑ j, ![(n:ℝ), 1] i * reading h j * W a i j) ∧
    reading [] 2 = reading [(true, false)] 2 ∧ tilted.best 2 [] ≠ tilted.best 2 [(true, false)] := by
  obtain ⟨-, -, b⟩ := key_must_know
  refine ⟨⟨fun a => if a then ![![4/5, -1/5, 2/5], ![21/10, -9/10, 9/5]] else ![![4/5, -1/5, 2/5], ![19/10, -1/10, 4/5]], fun n h hh a => ?_⟩, ?_, ?_⟩
  · obtain ⟨-, -, -, h4⟩ := first_reads h hh
    rw [h4, Life.next, Fintype.sum_bool, b, b]
    rcases hs : saw h with _ | _ | _ <;> cases a <;> simp [Fin.sum_univ_two, Fin.sum_univ_three, tilted, tryout, rate', rest', hs, saw] <;> ring
  · obtain ⟨-, -, -, h4⟩ := first_reads [] trivial
    obtain ⟨-, -, -, h5⟩ := first_reads [(true, false)] ⟨by simp [tilted, tryout, saw], trivial⟩
    rw [h4, h5]; simp [saw]
  · have h1 := b 0 []
    have h2 := b 0 [(true, false)]
    rw [zero_add] at h1 h2
    rw [h1, h2]; simp [rate', rest', saw]; norm_num
end Holds

/-! ### Reading the doubt -/

section Doubt'
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {S0 : k → ℝ} {φ : ℕ → k → ℝ} {y : ℕ → ℝ}

/-- **Doubt is what a memory gets wrong of its own keys.** Write with each key how it leans on `u` (that is one number of the key itself, if `P0 = 1` and `u` is a unit). What is then still missing of `u` is `P u`: the doubt, as it stands, that the write uses. -/
theorem own_key (u : k → ℝ) (t : ℕ) : P0 *ᵥ u - center v P0 0 φ (fun t => φ t ⬝ᵥ P0 *ᵥ u) t = cov v P0 φ t *ᵥ u := by
  induction t with
  | zero => simp [center, cov]
  | succ t ih =>
    have e : center v P0 0 φ (fun t => φ t ⬝ᵥ P0 *ᵥ u) t = P0 *ᵥ u - cov v P0 φ t *ᵥ u := by rw [← ih]; abel
    rw [center, cov, step_sub, e, sub_mulVec, vecMulVec_mulVec, dotProduct_sub, ← dotProduct_mulVec]
    ext i; simp; ring

/-- **A stage that is like none before is claimed as at the start**, and with the first doubt. Claims made of earlier stages, whatever came, say nothing of it. -/
theorem apart (x : k → ℝ) (t : ℕ) (far : ∀ i < t, x ⬝ᵥ P0 *ᵥ φ i = 0) : x ᵥ* cov v P0 φ t = x ᵥ* P0 ∧ x ⬝ᵥ center v P0 S0 φ y t = x ⬝ᵥ S0 := by
  induction t with
  | zero => exact ⟨rfl, rfl⟩
  | succ t ih =>
    obtain ⟨h1, h2⟩ := ih fun i hi => far i (by omega)
    have g : x ⬝ᵥ Belief.gain v (cov v P0 φ t) (φ t) = 0 := by rw [Belief.gain, dotProduct_smul, dotProduct_mulVec, h1, ← dotProduct_mulVec, far t (by omega), smul_zero]
    constructor
    · rw [cov, step_sub, vecMul_sub, h1, vecMul_vecMulVec, g, zero_smul, sub_zero]
    · rw [center, dotProduct_add, dotProduct_smul, g, h2, smul_zero, add_zero]
end Doubt'

/-! ### Belief and doubt along the asked keys are not enough -/

/-- Two unknowns, each good or bad by even odds. `true`: they are the same one. `false`: they have nothing to do with each other. Act `false` pays 0 and shows the first; act `true` shows the second and pays 1/2 if it is good, else -3/2. -/
noncomputable def tied (t : Bool) : Life Bool Bool where
  q h a o := match h.find? fun e => t || e.1 == a with
    | none => 1 / 2
    | some e => if o = e.2 then 1 else 0
  r _ a o := if a then (if o then 1 / 2 else -3 / 2) else 0
  pos h a o := by split <;> [norm_num; (split_ifs <;> norm_num)]
  one h a := by split <;> [norm_num; simp]

/-- **How doubts lean on each other has to be read too.** All that either act may bring at the start has the same odds and the same pay in both lives: same belief, same doubt along each key that can be asked. Yet one start is worth 1/4 and the other 0. -/
theorem cross_doubt : (tied true).q [] = (tied false).q [] ∧ (tied true).r = (tied false).r ∧ (tied true).best 2 [] = 1 / 4 ∧ (tied false).best 2 [] = 0 := by
  refine ⟨by funext a o; simp [tied], rfl, ?_, ?_⟩ <;>
    (simp only [Life.best, sup_bool]; simp [Life.next, tied]; try norm_num)

/-! ### Gaussian unknowns -/

section Normal
variable {k A : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A]

/-- The Bayes claim for `n` acts left, from the belief `m` and the whole doubt `P`, acts `a` with keys `x a`. What comes is what was foretold and a surprise, `√spread` times a draw from `μ`; it is written along the doubt. -/
noncomputable def claim (μ : Measure ℝ) (v : ℝ) (x : A → k → ℝ) : ℕ → Matrix k k ℝ → (k → ℝ) → ℝ
  | 0, _, _ => 0
  | n + 1, P, m => univ.sup' univ_nonempty fun a => x a ⬝ᵥ m + ∫ ξ, claim μ v x n (Belief.stepP v (x a) P) (m + (ξ * √(Belief.spread v P (x a))) • Belief.gain v P (x a)) ∂μ

variable {μ : Measure ℝ} [IsProbabilityMeasure μ] {v : ℝ} {x : A → k → ℝ}

/-- **What a wrong reading costs the claim.** If the belief that is read is wrong by at most `δ` along the keys of the acts, the claim made of it is wrong by at most `n δ`. `μ` is any law with a mean, the normal one too. -/
theorem claim_off (hμ : Integrable id μ) (n : ℕ) : ∀ (P : Matrix k k ℝ) (m m' : k → ℝ) (δ : ℝ), (∀ a, |x a ⬝ᵥ (m - m')| ≤ δ) → |claim μ v x n P m - claim μ v x n P m'| ≤ n * δ := by
  induction n with
  | zero => intro P m m' δ _; simp [claim]
  | succ n ih =>
    have int : ∀ (P : Matrix k k ℝ) (m : k → ℝ) (g : ℝ × (k → ℝ)), Integrable (fun ξ : ℝ => claim μ v x n P (m + (ξ * g.1) • g.2)) μ := fun P m g => by
      set B := univ.sup' univ_nonempty fun a => |g.1 * (x a ⬝ᵥ g.2)|
      have hB : ∀ ξ ξ' : ℝ, |claim μ v x n P (m + (ξ * g.1) • g.2) - claim μ v x n P (m + (ξ' * g.1) • g.2)| ≤ n * (|ξ - ξ'| * B) := fun ξ ξ' => ih P _ _ _ fun a => by
        have e : x a ⬝ᵥ (m + (ξ * g.1) • g.2 - (m + (ξ' * g.1) • g.2)) = (ξ - ξ') * (g.1 * (x a ⬝ᵥ g.2)) := by
          rw [add_sub_add_left_eq_sub, ← sub_smul, dotProduct_smul, smul_eq_mul]; ring
        rw [e, abs_mul]
        exact mul_le_mul_of_nonneg_left (le_sup' (fun a => |g.1 * (x a ⬝ᵥ g.2)|) (mem_univ a)) (abs_nonneg _)
      have B0 : 0 ≤ B := (abs_nonneg _).trans (le_sup' (fun a => |g.1 * (x a ⬝ᵥ g.2)|) (mem_univ (Classical.arbitrary A)))
      have cont : Continuous fun ξ : ℝ => claim μ v x n P (m + (ξ * g.1) • g.2) := by
        refine (LipschitzWith.of_dist_le_mul (K := Real.toNNReal (n * B)) fun ξ ξ' => ?_).continuous
        rw [Real.dist_eq, Real.dist_eq]; rw [Real.coe_toNNReal _ (by positivity)]; exact (hB ξ ξ').trans (le_of_eq (by ring))
      refine ((integrable_const |claim μ v x n P (m + ((0:ℝ) * g.1) • g.2)|).add ((hμ.norm).const_mul (n * B))).mono' cont.aestronglyMeasurable (.of_forall fun ξ => ?_)
      have h1 := hB ξ 0
      have h2 := abs_sub_abs_le_abs_sub (claim μ v x n P (m + (ξ * g.1) • g.2)) (claim μ v x n P (m + ((0:ℝ) * g.1) • g.2))
      simp only [Real.norm_eq_abs, id, Pi.add_apply]
      rw [sub_zero] at h1
      calc _ ≤ _ := sub_le_iff_le_add'.1 (h2.trans h1)
        _ = _ := by ring
    have half : ∀ (P : Matrix k k ℝ) (m m' : k → ℝ) (δ : ℝ), (∀ a, |x a ⬝ᵥ (m - m')| ≤ δ) → claim μ v x (n + 1) P m - claim μ v x (n + 1) P m' ≤ (n + 1 : ℕ) * δ := fun P m m' δ h => by
      rw [sub_le_iff_le_add', claim, claim]
      refine sup'_le _ _ fun a _ => ?_
      have h1 := (abs_le.1 (h a)).2
      rw [dotProduct_sub] at h1
      set c := √(Belief.spread v P (x a))
      set g := Belief.gain v P (x a)
      have h2 : ∫ ξ, claim μ v x n (Belief.stepP v (x a) P) (m + (ξ * c) • g) ∂μ ≤ ∫ ξ, (claim μ v x n (Belief.stepP v (x a) P) (m' + (ξ * c) • g) + n * δ) ∂μ :=
        integral_mono (int _ m (c, g)) ((int _ m' (c, g)).add (integrable_const _)) fun ξ => by
          have := (abs_le.1 (ih (Belief.stepP v (x a) P) (m + (ξ * c) • g) (m' + (ξ * c) • g) δ fun b => by rw [add_sub_add_right_eq_sub]; exact h b)).2
          beta_reduce; linarith
      rw [integral_add (int _ m' (c, g)) (integrable_const _), integral_const, probReal_univ, one_smul] at h2
      have h3 := le_sup' (fun a => x a ⬝ᵥ m' + ∫ ξ, claim μ v x n (Belief.stepP v (x a) P) (m' + (ξ * √(Belief.spread v P (x a))) • Belief.gain v P (x a)) ∂μ) (mem_univ a)
      beta_reduce at h3
      push_cast; linarith
    intro P m m' δ h
    refine abs_le.2 ⟨?_, half P m m' δ h⟩
    have := half P m' m δ fun a => by rw [← neg_sub, dotProduct_neg, abs_neg]; exact h a
    linarith
end Normal

/-! ### Does the one error press for it? -/

section Press
variable {k l : Type*} [Fintype k] [DecidableEq k] [Fintype l] [DecidableEq l] {v : ℝ} {P0 : Matrix k k ℝ} {Q0 : Matrix l l ℝ} {S0 : k → ℝ} {φ : ℕ → k → ℝ} {ψ : ℕ → l → ℝ} {y : ℕ → ℝ}

/-- The errors a learner makes on its way, each squared and measured by the size it foretold for it. -/
noncomputable def errors (v : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (N : ℕ) : ℝ :=
  ∑ t ∈ range N, (Belief.spread v (cov v P0 φ t) (φ t))⁻¹ * (y t - φ t ⬝ᵥ center v P0 S0 φ y t) ^ 2

lemma errors_eq (hv : 0 < v) (hP : P0.PosDef) (w : k → ℝ) (N : ℕ) : errors v P0 S0 φ y N + Belief.energy (cov v P0 φ N) (center v P0 S0 φ y N) w = Belief.energy P0 S0 w + v⁻¹ * ∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2 := by
  induction N with
  | zero => simp [errors, cov, center]
  | succ N ih =>
    have := Belief.bayes_step (φ := φ N) hv (cov_pos hv hP (φ := φ) N) (center v P0 S0 φ y N) w (y N)
    rw [errors] at ih ⊢
    rw [sum_range_succ, sum_range_succ, cov, center, mul_add]; linarith

lemma both_pos (hP : P0.PosDef) (hQ : Q0.PosDef) : (fromBlocks P0 0 0 Q0).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · rw [Matrix.IsHermitian, fromBlocks_conjTranspose, hP.isHermitian.eq, hQ.isHermitian.eq]; simp
  · obtain ⟨w, a, rfl⟩ : ∃ w a, x = Sum.elim w a := ⟨x ∘ Sum.inl, x ∘ Sum.inr, (Sum.elim_comp_inl_inr x).symm⟩
    rw [star_trivial, fromBlocks_mulVec]
    simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add, sumElim_dotProduct_sumElim]
    have h1 := hP.posSemidef.dotProduct_mulVec_nonneg w
    have h2 := hQ.posSemidef.dotProduct_mulVec_nonneg a
    simp only [star_trivial] at h1 h2
    by_cases hw : w = 0
    · have ha : a ≠ 0 := fun ha => hx (by rw [hw, ha]; ext (i | i) <;> rfl)
      have := hQ.dotProduct_mulVec_pos ha
      simp only [star_trivial] at this; linarith
    · have := hP.dotProduct_mulVec_pos hw
      simp only [star_trivial] at this; linarith

lemma energy_pos {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) (μ w : m → ℝ) : 0 ≤ Belief.energy P μ w := by
  have h := hP.inv.posSemidef.dotProduct_mulVec_nonneg (w - μ)
  rwa [star_trivial] at h

lemma both_energy (hP : P0.PosDef) (hQ : Q0.PosDef) (w : k → ℝ) (a : l → ℝ) : Belief.energy (fromBlocks P0 0 0 Q0) (Sum.elim S0 0) (Sum.elim w a) = Belief.energy P0 S0 w + Belief.energy Q0 0 a := by
  have h1 : IsUnit P0.det := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have h2 : IsUnit Q0.det := (Matrix.isUnit_iff_isUnit_det _).mp hQ.isUnit
  have e : (fromBlocks P0 0 0 Q0)⁻¹ = fromBlocks P0⁻¹ 0 0 Q0⁻¹ := inv_eq_right_inv (by rw [fromBlocks_multiply]; simp [mul_nonsing_inv _ h1, mul_nonsing_inv _ h2])
  have s : Sum.elim w a - Sum.elim S0 0 = Sum.elim (w - S0) (a - 0) := by ext (i | i) <;> simp
  rw [Belief.energy, e, s, fromBlocks_mulVec, Belief.energy, Belief.energy]
  simp [sumElim_dotProduct_sumElim]

/-- **What the errors on the way come to**, on any record: the least, over all fixed weights, of how far they are from the start and what they leave wrong. -/
theorem errors_least (hv : 0 < v) (hP : P0.PosDef) (N : ℕ) : IsLeast (Set.range fun w => Belief.energy P0 S0 w + v⁻¹ * ∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2) (errors v P0 S0 φ y N) := by
  constructor
  · refine ⟨center v P0 S0 φ y N, ?_⟩
    beta_reduce
    rw [← errors_eq hv hP, show Belief.energy (cov v P0 φ N) (center v P0 S0 φ y N) (center v P0 S0 φ y N) = 0 by simp [Belief.energy], add_zero]
  · rintro _ ⟨w, rfl⟩
    beta_reduce
    rw [← errors_eq hv hP]
    linarith [energy_pos (cov_pos hv hP (φ := φ) N) (center v P0 S0 φ y N) w]

/-- **The pressure to show what is known.** Two learners on one record, whatever it is and however high the start `S0`. One has the keys `φ`. In the other they also show `ψ`, begun at weight 0 with doubt `Q0` of its own. The errors on its way are the least over the weights of both, so they are never larger; and they are the same as long as what would be shown was the same (0) at all that was lived. -/
theorem pressure (hv : 0 < v) (hP : P0.PosDef) (hQ : Q0.PosDef) (N : ℕ) :
    let shown := errors v (fromBlocks P0 0 0 Q0) (Sum.elim S0 0) (fun t => Sum.elim (φ t) (ψ t)) y N
    IsLeast (Set.range fun x : (k → ℝ) × (l → ℝ) => Belief.energy P0 S0 x.1 + Belief.energy Q0 0 x.2 + v⁻¹ * ∑ t ∈ range N, (y t - (φ t ⬝ᵥ x.1 + ψ t ⬝ᵥ x.2)) ^ 2) shown ∧
      shown ≤ errors v P0 S0 φ y N ∧ ((∀ t < N, ψ t = 0) → shown = errors v P0 S0 φ y N) := by
  intro shown
  have h1 := errors_least (S0 := Sum.elim S0 0) (φ := fun t => Sum.elim (φ t) (ψ t)) (y := y) hv (both_pos hP hQ) N
  have h2 := errors_least (S0 := S0) (φ := φ) (y := y) hv hP N
  have e : ∀ (w : k → ℝ) (a : l → ℝ), Belief.energy (fromBlocks P0 0 0 Q0) (Sum.elim S0 0) (Sum.elim w a) + v⁻¹ * ∑ t ∈ range N, (y t - Sum.elim (φ t) (ψ t) ⬝ᵥ Sum.elim w a) ^ 2 =
      Belief.energy P0 S0 w + Belief.energy Q0 0 a + v⁻¹ * ∑ t ∈ range N, (y t - (φ t ⬝ᵥ w + ψ t ⬝ᵥ a)) ^ 2 := fun w a => by rw [both_energy hP hQ]; simp only [sumElim_dotProduct_sumElim]
  have h3 : IsLeast (Set.range fun x : (k → ℝ) × (l → ℝ) => Belief.energy P0 S0 x.1 + Belief.energy Q0 0 x.2 + v⁻¹ * ∑ t ∈ range N, (y t - (φ t ⬝ᵥ x.1 + ψ t ⬝ᵥ x.2)) ^ 2) shown := by
    constructor
    · obtain ⟨x, hx⟩ := h1.1
      refine ⟨(x ∘ Sum.inl, x ∘ Sum.inr), ?_⟩
      beta_reduce at hx ⊢
      rw [← e, Sum.elim_comp_inl_inr]; exact hx
    · rintro _ ⟨x, rfl⟩
      beta_reduce
      rw [← e]; exact h1.2 ⟨_, rfl⟩
  have h4 : shown ≤ errors v P0 S0 φ y N := by
    obtain ⟨w, hw⟩ := h2.1
    refine (h3.2 ⟨(w, 0), rfl⟩).trans (le_of_eq ?_)
    rw [← hw]; simp [Belief.energy]
  refine ⟨h3, h4, fun same => le_antisymm h4 ?_⟩
  obtain ⟨x, hx⟩ := h3.1
  refine (h2.2 ⟨x.1, rfl⟩).trans ?_
  rw [← hx]
  have : ∑ t ∈ range N, (y t - (φ t ⬝ᵥ x.1 + ψ t ⬝ᵥ x.2)) ^ 2 = ∑ t ∈ range N, (y t - φ t ⬝ᵥ x.1) ^ 2 := sum_congr rfl fun t ht => by rw [same t (mem_range.1 ht), zero_dotProduct, add_zero]
  beta_reduce
  rw [this]; linarith [energy_pos hQ 0 x.2]

/-- **How large it is: it counts first tries.** `U` are the acts lived with something not yet tried, `V` those with it tried, `d` how far the mean of what came of them differs. One claim for both does worse than one for each by `u s / (u + s) d²`, and so by at most `d²` for each first try, however long the life. -/
theorem counts {ι : Type*} [DecidableEq ι] {U V : Finset ι} (hUV : Disjoint U V) (hU : U.Nonempty) (hV : V.Nonempty) (y : ι → ℝ) (c : ℝ) :
    let mean := fun S : Finset ι => (∑ i ∈ S, y i) / #S
    let gain := (#U * #V : ℝ) / (#U + #V) * (mean U - mean V) ^ 2
    (∑ i ∈ U, (y i - mean U) ^ 2 + ∑ i ∈ V, (y i - mean V) ^ 2) + gain ≤ ∑ i ∈ U ∪ V, (y i - c) ^ 2 ∧
      (∑ i ∈ U, (y i - mean U) ^ 2 + ∑ i ∈ V, (y i - mean V) ^ 2) + gain = ∑ i ∈ U ∪ V, (y i - mean (U ∪ V)) ^ 2 ∧ gain ≤ #U * (mean U - mean V) ^ 2 := by
  intro mean gain
  have u0 : (0:ℝ) < #U := by exact_mod_cast hU.card_pos
  have s0 : (0:ℝ) < #V := by exact_mod_cast hV.card_pos
  have one : ∀ (S : Finset ι), (0:ℝ) < #S → ∀ c, ∑ i ∈ S, (y i - c) ^ 2 = ∑ i ∈ S, (y i - mean S) ^ 2 + #S * (mean S - c) ^ 2 := fun S hS c => by
    have h1 : ∑ i ∈ S, y i = #S * mean S := by simp only [mean]; field_simp
    have h2 : ∀ c, ∑ i ∈ S, (y i - c) ^ 2 = ∑ i ∈ S, y i ^ 2 - 2 * c * ∑ i ∈ S, y i + #S * c ^ 2 := fun c => by
      rw [mul_sum, ← sum_sub_distrib, ← nsmul_eq_mul, ← sum_const, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [h2 c, h2 (mean S), h1]; ring
  have m : mean (U ∪ V) = (#U * mean U + #V * mean V) / (#U + #V) := by
    simp only [mean]; rw [sum_union hUV, card_union_of_disjoint hUV]; push_cast; field_simp
  have key : ∀ c, #U * (mean U - c) ^ 2 + #V * (mean V - c) ^ 2 = gain + (#U + #V) * (mean (U ∪ V) - c) ^ 2 := fun c => by
    rw [m]; simp only [gain]; field_simp; ring
  refine ⟨?_, ?_, ?_⟩
  · rw [sum_union hUV, one U u0 c, one V s0 c]
    have : 0 ≤ (#U + #V : ℝ) * (mean (U ∪ V) - c) ^ 2 := by positivity
    linarith [key c]
  · rw [sum_union hUV, one U u0 (mean (U ∪ V)), one V s0 (mean (U ∪ V))]
    have := key (mean (U ∪ V)); rw [sub_self] at this; linarith
  · refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    rw [div_le_iff₀ (by positivity)]; nlinarith

/-- **While high claims are corrected.** One claim for an act, begun at `H` with doubt `p`. The other learner also sees if the act was tried before (`V`: the times it was), with weight 0 and doubt `q` to begin with. `U` are the other times. What showing takes off the errors on the way is at least the gain of `counts`, less what it costs to come down from `H` and to learn the difference `d`. -/
theorem coming_down {v p q H : ℝ} (hv : 0 < v) (hp : 0 < p) (hq : 0 < q) (y : ℕ → ℝ) {N : ℕ} {U V : Finset ℕ} (hN : U ∪ V = range N) (hUV : Disjoint U V) (hU : U.Nonempty) (hV : V.Nonempty) :
    let mean := fun S : Finset ℕ => (∑ i ∈ S, y i) / #S
    let d := mean V - mean U
    let φ : ℕ → Unit → ℝ := fun _ _ => 1
    let ψ : ℕ → Unit → ℝ := fun t _ => if t ∈ V then 1 else 0
    v⁻¹ * ((#U * #V : ℝ) / (#U + #V) * d ^ 2) - (H - mean U) ^ 2 / p - d ^ 2 / q ≤
      errors v (p • 1) (fun _ => H) φ y N - errors v (fromBlocks (p • 1) 0 0 (q • 1)) (Sum.elim (fun _ => H) 0) (fun t => Sum.elim (φ t) (ψ t)) y N := by
  intro mean d φ ψ
  have pos : ∀ {p : ℝ}, 0 < p → (p • (1 : Matrix Unit Unit ℝ)).PosDef := fun hp => PosDef.one.smul hp
  have en : ∀ {p : ℝ}, 0 < p → ∀ a b : Unit → ℝ, Belief.energy (p • 1) a b = (b () - a ()) ^ 2 / p := fun {p} hp a b => by
    have : (p • (1 : Matrix Unit Unit ℝ))⁻¹ = p⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ hp.ne']; simp)
    rw [Belief.energy, this]; simp [smul_mulVec, dotProduct]; field_simp
  have h1 := (pressure (S0 := fun _ : Unit => H) (φ := φ) (ψ := ψ) (y := y) hv (pos hp) (pos hq) N).1.2 ⟨(fun _ => mean U, fun _ => d), rfl⟩
  obtain ⟨w, hw⟩ := (errors_least (S0 := fun _ : Unit => H) (φ := φ) (y := y) hv (pos hp) N).1
  have h2 := (counts hUV hU hV y (w ())).1
  have h3 : ∑ t ∈ range N, (y t - (φ t ⬝ᵥ (fun _ => mean U) + ψ t ⬝ᵥ fun _ => d)) ^ 2 = ∑ i ∈ U, (y i - mean U) ^ 2 + ∑ i ∈ V, (y i - mean V) ^ 2 := by
    rw [← hN, sum_union hUV]
    congr 1 <;> refine sum_congr rfl fun t ht => ?_
    · have : t ∉ V := disjoint_left.1 hUV ht
      simp [φ, ψ, dotProduct, this]
    · simp [φ, ψ, dotProduct, ht, d]
  have h4 : ∑ t ∈ range N, (y t - φ t ⬝ᵥ w) ^ 2 = ∑ i ∈ U ∪ V, (y i - w ()) ^ 2 := by rw [hN]; exact sum_congr rfl fun t _ => by simp [φ, dotProduct]
  beta_reduce at h1 hw
  dsimp only at h1
  rw [h3, en hp, en hq] at h1
  rw [h4, en hp] at hw
  have h5 := mul_le_mul_of_nonneg_left h2 (inv_nonneg.2 hv.le)
  have h6 : 0 ≤ (w () - H) ^ 2 / p := by positivity
  have h7 : (mean U - mean V) ^ 2 = d ^ 2 := by simp only [d]; ring
  have h8 : (mean U - H) ^ 2 / p = (H - mean U) ^ 2 / p := by ring
  simp only [mean] at h5 h7
  rw [h7, mul_add] at h5
  simp only [Pi.zero_apply, sub_zero, mean] at h1 h8 ⊢
  rw [h8] at h1
  linarith
end Press

/-! ### What it is worth in pay -/

section Blind'

lemma tilted_next (h : List (Bool × Bool)) (F : List (Bool × Bool) → ℝ) : tilted.next h false F = 3 / 5 + F ((false, true) :: h) ∧
    tilted.next h true F = match saw h with | none => 1 / 2 + (F ((true, true) :: h) + F ((true, false) :: h)) / 2 | some true => 1 + F ((true, true) :: h) | some false => F ((true, false) :: h) := by
  rcases hs : saw h with _ | _ | _ <;> simp [Life.next, tilted, tryout, hs]; ring

lemma after (act : ℕ → Bool) : ∀ n h h', saw h = some true → saw h' = some false → tilted.pay (fun n _ => act n) n h + tilted.pay (fun n _ => act n) n h' ≤ 2 * (n * (3 / 5))
  | 0, _, _, _, _ => by simp [Life.pay]
  | n + 1, h, h', h1, h2 => by
    rw [Life.pay, Life.pay]
    cases ha : act n
    · have := after act n ((false, true) :: h) ((false, true) :: h') h1 h2
      rw [(tilted_next _ _).1, (tilted_next _ _).1]; push_cast; linarith
    · have := after act n ((true, true) :: h) ((true, false) :: h') rfl rfl
      rw [(tilted_next _ _).2, (tilted_next _ _).2, h1, h2]; push_cast; linarith

/-- **What showing is worth in pay, for one unknown.** Acts that don't depend on what was seen earn at most 3/5 each, whatever they are; the best earns `(n + 2) / 5 - 3 / 10` more (`Pace.key_must_know`). A claim at a key that hides what is known leads to such acts as long as its weights stand still. If they are written, they are themselves a memory of the unknown, and this says nothing. -/
theorem hidden (act : ℕ → Bool) : ∀ n h, saw h = none → tilted.pay (fun n _ => act n) n h ≤ n * (3 / 5)
  | 0, _, _ => by simp [Life.pay]
  | n + 1, h, hs => by
    rw [Life.pay]
    cases ha : act n
    · have := hidden act n ((false, true) :: h) hs
      rw [(tilted_next _ _).1]; push_cast; linarith
    · have := after act n ((true, true) :: h) ((true, false) :: h) rfl rfl
      rw [(tilted_next _ _).2, hs]; push_cast; linarith
/-- **Across lives the error presses the other way.** The mean square of the write is the part that could be foreseen, squared, and the surprise. The surprise is what is learnt of pay and of pay to come, and no right claim is without it: at the Bayes claims the first try of `tilted`, with `n + 2` acts to come after it, has `(1/2 + (n + 2) / 5)²`. The life that never tries, at claims of what it earns, has no error whatever comes. So the error may only be compared, or made small, with what came held fixed. A write that also moves the claim it is measured against makes the surprise small too, and with it what finding out is worth. -/
theorem surprise : (∀ {A O : Type} [Fintype O] (L : Life A O) (F : ℕ → List (A × O) → ℝ) n h a, ∑ o, L.q h a o * (L.r h a o + F n ((a, o) :: h) - F (n + 1) h) ^ 2 = L.write F n h a ^ 2 + ∑ o, L.q h a o * (L.r h a o + F n ((a, o) :: h) - L.next h a (F n)) ^ 2) ∧
    (∀ n, ∑ o, tilted.q [] true o * (tilted.r [] true o + tilted.best (n + 2) [(true, o)] - tilted.best (n + 3) []) ^ 2 = (1 / 2 + (n + 2) / 5) ^ 2) ∧
    ∀ (n : ℕ) h o, tilted.r h false o + n * (3 / 5) - (n + 1 : ℕ) * (3 / 5) = 0 := by
  refine ⟨fun L F n h a => ?_, fun n => ?_, fun n h o => by simp [tilted]; ring⟩
  · have h1 := L.one h a
    set X := fun o => L.r h a o + F n ((a, o) :: h)
    have h2 : ∑ o, L.q h a o * X o = L.next h a (F n) := rfl
    have h3 : ∀ c, ∑ o, L.q h a o * (X o - c) ^ 2 = ∑ o, L.q h a o * X o ^ 2 - 2 * c * L.next h a (F n) + c ^ 2 := fun c => by
      rw [← h2, mul_sum, ← sum_sub_distrib, ← mul_one (c ^ 2), ← h1, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
    change ∑ o, L.q h a o * (X o - F (n + 1) h) ^ 2 = _ + ∑ o, L.q h a o * (X o - L.next h a (F n)) ^ 2
    rw [h3, h3, Life.write]; ring
  · obtain ⟨-, -, b⟩ := key_must_know
    have b3 := b (n + 1) []
    rw [show n + 1 + 2 = n + 3 from rfl] at b3
    rw [Fintype.sum_bool, b3, b, b]
    simp [tilted, tryout, rate', rest', saw]; ring
end Blind'

/-! ### Weights learn too -/

section Late

def tries (h : List (Bool × Bool)) : ℕ := h.countP Prod.fst

/-- Act `true` costs `c`. If `b`, then after `k` tries the learner has got good enough at using what it finds, and each further try pays `g`. If not, that never comes. -/
noncomputable def late (k : ℕ) (c g : ℝ) (b : Bool) : Life Bool Bool where
  q h a o := if o = (a && b && decide (k ≤ tries h)) then 1 else 0
  r _ a o := if a then (if o then g else -c) else 0
  pos h a o := by split_ifs <;> norm_num
  one h a := by simp

lemma late_next (k : ℕ) (c g : ℝ) (b : Bool) (h : List (Bool × Bool)) (F : List (Bool × Bool) → ℝ) :
    (late k c g b).next h false F = F ((false, false) :: h) ∧ (b = false ∨ tries h < k → (late k c g b).next h true F = -c + F ((true, false) :: h)) ∧ (k ≤ tries h → (late k c g true).next h true F = g + F ((true, true) :: h)) := by
  refine ⟨by simp [Life.next, late], ?_, fun hk => by simp [Life.next, late, hk]⟩
  rintro (rfl | hk)
  · simp [Life.next, late]
  · simp [Life.next, late, Nat.not_le.2 hk]

lemma tries_cons (h : List (Bool × Bool)) (o : Bool) : tries ((true, o) :: h) = tries h + 1 ∧ tries ((false, o) :: h) = tries h := by simp [tries]

/-- **That one will get better can't be read off one's own life before one has.** Whatever a learner makes of its record, it pays the `k` tries where nothing ever comes of them, or it earns nothing where they would have paid `n g - k c`. What it holds of its own getting better is there from the start, or comes from something alike. -/
theorem must_be_brought {k : ℕ} {c g : ℝ} (hc : 0 ≤ c) (π : ℕ → List (Bool × Bool) → Bool) (N : ℕ) :
    ((late k c g false).pay π N [] ≤ -(k * c) ∨ (late k c g true).pay π N [] ≤ 0) ∧ ∀ n, (late k c g true).pay (fun _ _ => true) (n + k) [] = n * g - k * c := by
  have low : ∀ n h, (late k c g false).pay π n h ≤ 0 := fun n => by
    induction n with
    | zero => intro h; exact le_rfl
    | succ n ih =>
      intro h; rw [Life.pay]
      cases π n h
      · rw [(late_next ..).1]; exact ih _
      · rw [(late_next ..).2.1 (.inl rfl)]; linarith [ih ((true, false) :: h)]
  have go : ∀ n j h, tries h + j = k → (late k c g false).pay π n h ≤ -(j * c) ∨ (late k c g true).pay π n h ≤ 0 := fun n => by
    induction n with
    | zero => intro j h _; exact .inr le_rfl
    | succ n ih =>
      intro j h hj
      rcases j with _ | j
      · left; simpa using low (n + 1) h
      · rw [Life.pay, Life.pay]
        cases π n h
        · rw [(late_next ..).1, (late_next ..).1]
          exact ih (j + 1) _ (by rw [(tries_cons h _).2, hj])
        · rw [(late_next ..).2.1 (.inl rfl), (late_next ..).2.1 (.inr (by omega))]
          rcases ih j ((true, false) :: h) (by rw [(tries_cons h _).1]; omega) with h1 | h1
          · left; push_cast; linarith
          · right; linarith
  refine ⟨by simpa using go N k [] (by simp [tries]), fun n => ?_⟩
  have full : ∀ n h, k ≤ tries h → (late k c g true).pay (fun _ _ => true) n h = n * g := fun n => by
    induction n with
    | zero => intro h _; simp [Life.pay]
    | succ n ih => intro h hk; rw [Life.pay, (late_next k c g true h _).2.2 hk, ih ((true, true) :: h) (by rw [(tries_cons h true).1]; omega)]; push_cast; ring
  have up : ∀ j h, tries h + j = k → (late k c g true).pay (fun _ _ => true) (n + j) h = n * g - j * c := fun j => by
    induction j with
    | zero => intro h hj; simpa using full n h (by omega)
    | succ j ih =>
      intro h hj
      rw [show n + (j + 1) = n + j + 1 from rfl, Life.pay, (late_next ..).2.1 (.inr (by omega)), ih ((true, false) :: h) (by rw [(tries_cons h _).1]; omega)]
      push_cast; ring
  exact up k [] (by simp [tries])
end Late
end Stack
end Bamdp

#print axioms Bamdp.Stack.holds
#print axioms Bamdp.Stack.own_key
#print axioms Bamdp.Stack.cross_doubt
#print axioms Bamdp.Stack.claim_off
#print axioms Bamdp.Stack.errors_least
#print axioms Bamdp.Stack.pressure
#print axioms Bamdp.Stack.counts
#print axioms Bamdp.Stack.coming_down
#print axioms Bamdp.Stack.hidden
#print axioms Bamdp.Stack.surprise
#print axioms Bamdp.Stack.apart
#print axioms Bamdp.Stack.must_be_brought
