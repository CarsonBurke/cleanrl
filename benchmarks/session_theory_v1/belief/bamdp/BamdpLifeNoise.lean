import BamdpLifeList

/-!
# `BamdpLifeList` with noise, without broken promises, and with luck

By the reviewer of `BamdpLifeList`. `rule_noisy`: the rule exists with choices known when they are made. `noisy_lived`: all hypotheses of `life` and `life_likely` hold together for finitely many wants whose state is moved by practice, with normal noise and no jumps. That such noise exists is in `review/NoiseExists.lean`.
`life_still`: for wants that stay as they are the term with broken promises is not needed. `life_luck`: `jumps` replaced by `luck`, linear in each surprise with factors known before it, and what a phase lost by bad luck, once per phase. That `luck` has mean 0 is by hand.
-/

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal
open Bamdp.Gaussian Bamdp.Frozen
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.LifeList

section Tools
variable {Ω W B : Type*} {m : MeasurableSpace Ω} [MeasurableSpace B]

/-- A family of measurable functions, read at a measurable index with countably many values. -/
lemma meas_at {J : Type*} [Countable J] {F : J → Ω → B} (hF : ∀ j, Measurable (F j)) {τ : Ω → J} (hτ : ∀ j, MeasurableSet {ω | τ ω = j}) : Measurable fun ω => F (τ ω) ω := by
  intro s hs
  have : (fun ω => F (τ ω) ω) ⁻¹' s = ⋃ j, {ω | τ ω = j} ∩ F j ⁻¹' s := by
    ext ω; simp
  rw [this]
  exact MeasurableSet.iUnion fun j => (hτ j).inter (hF j hs)

/-- What depends on the past choices only through the first `n`, and is measurable for each fixed course, is measurable along a measurable course. -/
lemma meas_course [Finite W] [Nonempty W] {w : Ω → ℕ → W} {n : ℕ} (hw : ∀ u < n, ∀ a, MeasurableSet {ω | w ω u = a}) {F : Ω → (ℕ → W) → B} (hF : ∀ f, Measurable fun ω => F ω f)
    (hc : ∀ ω f f', (∀ u < n, f u = f' u) → F ω f = F ω f') : Measurable fun ω => F ω (w ω) := by
  let ext : (Fin n → W) → ℕ → W := fun p u => if h : u < n then p ⟨u, h⟩ else Classical.arbitrary W
  have h := meas_at (J := Fin n → W) (F := fun p ω => F ω (ext p)) (fun p => hF _) (τ := fun ω u => w ω u) fun p => by
    have : {ω | (fun u : Fin n => w ω u) = p} = ⋂ u : Fin n, {ω | w ω u = p u} := by ext ω; simp [funext_iff]
    rw [this]; exact MeasurableSet.iInter fun u => hw u u.2 _
  convert h using 2 with ω
  exact hc ω _ _ fun u hu => by simp only [ext]; rw [dite_eq_left hu]

/-- One maximiser of `f`, which depends on `f` only through the set of its maximisers. -/
noncomputable def top [Nonempty W] (f : W → ℝ) : W := Classical.epsilon fun a => a ∈ {a | ∀ b, f b ≤ f a}

lemma top_spec [Finite W] [Nonempty W] (f : W → ℝ) (b : W) : f b ≤ f (top f) :=
  (Classical.epsilon_spec (p := fun a => a ∈ {a | ∀ b, f b ≤ f a}) (Finite.exists_max f)) b

lemma meas_top [Finite W] [Nonempty W] {F : Ω → W → ℝ} (hF : ∀ a, Measurable fun ω => F ω a) (a : W) : MeasurableSet {ω | top (F ω) = a} := by
  have h : ∀ M : Set W, MeasurableSet {ω | {a | ∀ b, F ω b ≤ F ω a} = M} := fun M => by
    have : {ω | {a | ∀ b, F ω b ≤ F ω a} = M} = ⋂ a, {ω | (∀ b, F ω b ≤ F ω a) ↔ a ∈ M} := by ext ω; simp [Set.ext_iff]
    rw [this]
    refine MeasurableSet.iInter fun a => ?_
    have h1 : MeasurableSet {ω | ∀ b, F ω b ≤ F ω a} := by rw [Set.ofPred_forall]; exact MeasurableSet.iInter fun b => measurableSet_le (hF b) (hF a)
    by_cases h2 : a ∈ M
    · simpa [h2] using h1
    · have h3 : {ω | (∀ b, F ω b ≤ F ω a) ↔ a ∈ M} = {ω | ∀ b, F ω b ≤ F ω a}ᶜ := by ext ω; simp only [Set.mem_ofPred_eq, Set.mem_compl_iff, h2, iff_false]
      rw [h3]; exact h1.compl
  have : {ω | top (F ω) = a} = ⋃ M : {M : Set W // (Classical.epsilon fun a => a ∈ M) = a}, {ω | {a | ∀ b, F ω b ≤ F ω a} = M.1} := by
    ext ω; simp [top]
  rw [this]
  exact MeasurableSet.iUnion fun M => h M.1
end Tools

section Noise
variable {k Ω W : Type*} [Fintype k] [DecidableEq k] {v ℓ β : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ}

/-- For a fixed course of choices, all that the rule computes at time `t` is known at time `t`. -/
lemma meas_memory {m : MeasurableSpace Ω} (hv : 0 < v) (hP : P0.PosDef) {φ : Ω → ℕ → k → ℝ} {y : Ω → ℕ → ℝ} {t : ℕ} (mφ : ∀ u < t, Measurable fun ω => φ ω u) (my : ∀ u < t, Measurable fun ω => y ω u) :
    ∀ s ≤ t, Measurable (fun ω => cov v P0 (φ ω) s) ∧ Measurable (fun ω => center v P0 S0 (φ ω) (y ω) s) ∧ ∀ n, MeasurableSet {ω | fresh v ℓ P0 (φ ω) s = n} := by
  have h1 : ∀ s ≤ t, Measurable fun ω => cov v P0 (φ ω) s := by
    intro s
    induction s with
    | zero => intro _; exact measurable_const
    | succ s ih =>
      intro hs
      have h := ih (by omega)
      exact meas_kda (fun i => meas_gain v h (mφ s (by omega)) i) (mφ s (by omega)) measurable_const h
  have h2 : ∀ s ≤ t, Measurable fun ω => center v P0 S0 (φ ω) (y ω) s := by
    intro s
    induction s with
    | zero => intro _; exact measurable_const
    | succ s ih =>
      intro hs
      have h := ih (by omega)
      refine measurable_pi_iff.2 fun i => ?_
      exact ((measurable_pi_apply i).comp h).add (((my s (by omega)).sub (meas_dot (mφ s (by omega)) h)).mul (meas_gain v (h1 s (by omega)) (mφ s (by omega)) i))
  refine fun s hs => ⟨h1 s hs, h2 s hs, ?_⟩
  induction s with
  | zero => intro n; simp only [fresh]; exact MeasurableSet.const _
  | succ s ih =>
    intro n
    have h := ih (by omega)
    have h3 : Measurable fun ω => cov v P0 (φ ω) (fresh v ℓ P0 (φ ω) s) := by
      have := meas_at (F := fun j ω => cov v P0 (φ ω) (min j t)) (fun j => h1 _ (min_le_right _ _)) (τ := fun ω => fresh v ℓ P0 (φ ω) s) h
      convert this using 3 with ω
      exact (min_eq_left ((fresh_le hv hP s).trans (by omega))).symm
    have h4 : MeasurableSet {ω | Real.log (cov v P0 (φ ω) (fresh v ℓ P0 (φ ω) s)).det - Real.log (cov v P0 (φ ω) (s + 1)).det < ℓ} :=
      measurableSet_lt ((Real.measurable_log.comp (meas_det h3)).sub (Real.measurable_log.comp (meas_det (h1 _ hs)))) measurable_const
    have : {ω | fresh v ℓ P0 (φ ω) (s + 1) = n} = ({ω | Real.log (cov v P0 (φ ω) (fresh v ℓ P0 (φ ω) s)).det - Real.log (cov v P0 (φ ω) (s + 1)).det < ℓ} ∩ {ω | fresh v ℓ P0 (φ ω) s = n}) ∪
        ({ω | Real.log (cov v P0 (φ ω) (fresh v ℓ P0 (φ ω) s)).det - Real.log (cov v P0 (φ ω) (s + 1)).det < ℓ}ᶜ ∩ {_ω | s + 1 = n}) := by
      ext ω
      simp only [Set.mem_ofPred_eq, Set.mem_union, Set.mem_inter_iff, Set.mem_compl_iff]
      rw [fresh]; split_ifs with h5 <;> simp [h5]
    rw [this]
    exact (h4.inter (h n)).union (h4.compl.inter (MeasurableSet.const _))

/-- **The rule exists with noise.** Finitely many wants. Features and pays may depend on the choices so far and on chance. There is one course of choices per outcome that follows the largest claim at all times, and each choice is known when it is made. -/
theorem rule_noisy [Finite W] [Nonempty W] {mΩ : MeasurableSpace Ω} {ℱ : Filtration ℕ mΩ} (hv : 0 < v) (hP : P0.PosDef) (ψ : Ω → (ℕ → W) → ℕ → W → k → ℝ) (φ : Ω → (ℕ → W) → ℕ → k → ℝ) (y : Ω → (ℕ → W) → ℕ → ℝ)
    (hψ : ∀ ω f f' t, (∀ u < t, f u = f' u) → ψ ω f t = ψ ω f' t) (hφ : ∀ ω f f' t, (∀ u ≤ t, f u = f' u) → φ ω f t = φ ω f' t) (hy : ∀ ω f f' t, (∀ u ≤ t, f u = f' u) → y ω f t = y ω f' t)
    (mψ : ∀ f t a, Measurable[ℱ t] fun ω => ψ ω f t a) (mφ : ∀ f t, Measurable[ℱ (t + 1)] fun ω => φ ω f t) (my : ∀ f t, Measurable[ℱ (t + 1)] fun ω => y ω f t) :
    ∃ w : Ω → ℕ → W, (∀ t a, MeasurableSet[ℱ t] {ω | w ω t = a}) ∧ ∀ ω t a, claim β (cov v P0 (φ ω (w ω))) (center v P0 S0 (φ ω (w ω)) (y ω (w ω))) (ψ ω (w ω)) (fresh v ℓ P0 (φ ω (w ω)) t) t a ≤
      claim β (cov v P0 (φ ω (w ω))) (center v P0 S0 (φ ω (w ω)) (y ω (w ω))) (ψ ω (w ω)) (fresh v ℓ P0 (φ ω (w ω)) t) t (w ω t) := by
  let C : Ω → (ℕ → W) → ℕ → W → ℝ := fun ω w t a => claim β (cov v P0 (φ ω w)) (center v P0 S0 (φ ω w) (y ω w)) (ψ ω w) (fresh v ℓ P0 (φ ω w) t) t a
  have hC : ∀ ω f f' t, (∀ u < t, f u = f' u) → C ω f t = C ω f' t := fun ω f f' t h => by
    have h0 : ∀ u < t, φ ω f u = φ ω f' u := fun u hu => hφ ω f f' u fun j hj => h j (by omega)
    have h1 : ∀ u < t, y ω f u = y ω f' u := fun u hu => hy ω f f' u fun j hj => h j (by omega)
    have hf := fresh_le (ℓ := ℓ) (φ := φ ω f') hv hP t
    funext a
    simp only [C, claim]
    rw [fresh_congr hv hP h0, cov_congr fun u hu => h0 u (lt_of_lt_of_le hu hf), center_congr (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => h1 u (lt_of_lt_of_le hu hf), hψ ω f f' t h]
  have mC : ∀ f t a, Measurable[ℱ t] fun ω => C ω f t a := fun f t a => by
    let _ : MeasurableSpace Ω := ℱ t
    have hm := meas_memory (v := v) (ℓ := ℓ) (P0 := P0) (S0 := S0) (φ := fun ω => φ ω f) (y := fun ω => y ω f) (t := t) hv hP (fun u hu => (mφ f u).mono (ℱ.mono hu) le_rfl) (fun u hu => (my f u).mono (ℱ.mono hu) le_rfl)
    have h1 := meas_at (F := fun j ω => cov v P0 (φ ω f) (min j t)) (fun j => (hm _ (min_le_right _ _)).1) (hm t le_rfl).2.2
    have h2 := meas_at (F := fun j ω => center v P0 S0 (φ ω f) (y ω f) (min j t)) (fun j => (hm _ (min_le_right _ _)).2.1) (hm t le_rfl).2.2
    simp only [fun ω => min_eq_left (fresh_le (ℓ := ℓ) (φ := φ ω f) hv hP t)] at h1 h2
    exact (meas_dot (mψ f t a) h2).add ((meas_dot (mψ f t a) (meas_mulVec h1 (mψ f t a))).sqrt.const_mul β)
  have ex : ∀ ω, ∃ w : ℕ → W, ∀ t, w t = top (C ω w t) := fun ω => exists_seq (fun w t => top (C ω w t)) fun f f' t h => by rw [hC ω f f' t h]
  choose w hw using ex
  refine ⟨w, fun t => ?_, fun ω t a => ?_⟩
  · induction t using Nat.strong_induction_on with
    | _ t ih =>
      intro a
      let _ : MeasurableSpace Ω := ℱ t
      have h1 : ∀ b, Measurable fun ω => C ω (w ω) t b := fun b =>
        meas_course (n := t) (F := fun ω f => C ω f t b) (fun u hu c => ℱ.mono hu.le _ (ih u hu c)) (fun f => mC f t b) fun ω f f' h => by rw [hC ω f f' t h]
      have h2 := meas_top (F := fun ω => C ω (w ω) t) h1 a
      simpa only [← hw] using h2
  · have h := top_spec (C ω (w ω) t) a
    rw [← hw ω t] at h; exact h

/-! ### All hypotheses at once, with noise and growth -/

variable {Z : Type*}

/-- Features of the pay to come of `a` from state `z` at time `t` on, for `r` episodes. `f t z a`: features of one episode. `mv t z a`: the state after it, whatever moves it: own practice, that of others, time. -/
def plan (mv : ℕ → Z → W → Z) (f : ℕ → Z → W → k → ℝ) : ℕ → ℕ → Z → W → k → ℝ
  | 0, _, _, _ => 0
  | r + 1, t, z, a => f t z a + plan mv f r (t + 1) (mv t z a) a

/-- The state after `t` episodes of a course of choices. -/
def state (mv : ℕ → Z → W → Z) (z0 : Z) (h : ℕ → W) : ℕ → Z
  | 0 => z0
  | t + 1 => mv t (state mv z0 h t) (h t)

lemma state_congr {mv : ℕ → Z → W → Z} {z0 : Z} {h h' : ℕ → W} : ∀ {t : ℕ}, (∀ u < t, h u = h' u) → state mv z0 h t = state mv z0 h' t
  | 0, _ => rfl
  | t + 1, e => by rw [state, state, state_congr fun u hu => e u (by omega), e t (by omega)]

variable {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}

/-- **An instance with noise and growth.** Finitely many wants, any state that practice moves, pay with normal noise that is independent of the past. The rule exists, knows each choice when it makes it, and has at once: every hypothesis of `life` in every outcome, no jumps,
`Noisy`, and so the conclusion of `life_likely`. `hc` says that an episode of `b` delays `a` by at most `c`. -/
theorem noisy_lived [Nonempty k] [Finite W] [Nonempty W] (hv : 0 < v) (hP : P0.PosDef) {u : ℕ → Ω → ℝ} (mu : ∀ t, Measurable[ℱ (t + 1)] (u t)) (ind : ∀ t, @IndepFun Ω Ω ℝ mΩ (ℱ t) _ id (u t) Pr)
    (law : ∀ t, Pr.map (u t) = volume.withDensity fun x => ENNReal.ofReal (Belief.normal 0 v x)) (mv : ℕ → Z → W → Z) (f : ℕ → Z → W → k → ℝ) (z0 : Z) (N : ℕ) {c L X δ : ℝ} (hc0 : 0 ≤ c)
    (hc : ∀ t < N, ∀ z a b, plan mv f (N - t) t z a ⬝ᵥ θ - plan mv f (N - (t + 1)) (t + 1) (mv t z b) a ⬝ᵥ θ ≤ f t z b ⬝ᵥ θ + c) (hL0 : 0 ≤ L) (hL : ∀ t z a, f t z a ⬝ᵥ f t z a ≤ L) (hX : ∀ t z a, f t z a ⬝ᵥ P0 *ᵥ f t z a ≤ X)
    (hδ : 0 < δ) (hℓ : 0 < ℓ) (hβ : √(Belief.energy P0 S0 θ + room v L N P0 + 2 * Real.log (1 / δ)) ≤ β) : ∃ w : Ω → ℕ → W, (∀ t a, MeasurableSet[ℱ t] {ω | w ω t = a}) ∧
      let ψ : Ω → ℕ → W → k → ℝ := fun ω t a => plan mv f (N - t) t (state mv z0 (w ω) t) a
      let φ : Ω → ℕ → k → ℝ := fun ω t => if t < N then f t (state mv z0 (w ω) t) (w ω t) else 0
      let y : Ω → ℕ → ℝ := fun ω t => φ ω t ⬝ᵥ θ + u t ω
      (∀ ω, Lived v ℓ β c 0 P0 θ N (ψ ω) (φ ω) (fun t a => ψ ω t a ⬝ᵥ θ) (w ω) (center v P0 S0 (φ ω) (y ω))) ∧ (∀ ω t, jump (ψ ω) (φ ω) (w ω) t = 0) ∧ Noisy Pr ℱ v θ φ y ∧
      Pr {ω | ¬ ∀ a D, 0 ≤ D → (∀ t < N, broken (claim β (cov v P0 (φ ω)) (center v P0 S0 (φ ω) (y ω)) (ψ ω)) (fun t a => ψ ω t a ⬝ᵥ θ) (w ω) (fresh v ℓ P0 (φ ω)) c 0 a t ≤ D) →
        ψ ω 0 a ⬝ᵥ θ - ∑ t ∈ range N, y ω t ≤ ∑ t ∈ range N, -u t ω + 2 * β * √(N * (Real.exp ℓ * ((v + X) * room v L N P0))) + room v L N P0 / ℓ * D} ≤ ENNReal.ofReal δ := by
  let Ψ : (ℕ → W) → ℕ → W → k → ℝ := fun h t a => plan mv f (N - t) t (state mv z0 h t) a
  let Φ : (ℕ → W) → ℕ → k → ℝ := fun h t => if t < N then f t (state mv z0 h t) (h t) else 0
  have cΨ : ∀ h h' t, (∀ u < t, h u = h' u) → Ψ h t = Ψ h' t := fun h h' t e => by simp only [Ψ, state_congr e]
  have cΦ : ∀ h h' t, (∀ u ≤ t, h u = h' u) → Φ h t = Φ h' t := fun h h' t e => by simp only [Φ, state_congr fun u hu => e u hu.le, e t le_rfl]
  obtain ⟨w, mw, hw⟩ := rule_noisy (ℱ := ℱ) (β := β) (ℓ := ℓ) (S0 := S0) hv hP (fun _ => Ψ) (fun _ => Φ) (fun ω h t => Φ h t ⬝ᵥ θ + u t ω) (fun _ => cΨ) (fun _ => cΦ) (fun ω h h' t e => by simp only [cΦ h h' t e])
    (fun _ _ _ => measurable_const) (fun _ _ => measurable_const) (fun h t => (mu t).const_add _)
  have mΦ : ∀ t, Measurable[ℱ t] fun ω => Φ (w ω) t := fun t => by
    let _ : MeasurableSpace Ω := ℱ t
    exact meas_course (n := t + 1) (F := fun _ h => Φ h t) (fun u hu a => ℱ.mono (Nat.lt_succ_iff.1 hu) _ (mw u a)) (fun _ => measurable_const) fun _ h h' e => cΦ h h' t fun u hu => e u (by omega)
  have hj : ∀ ω t, Ψ (w ω) t (w ω t) - Ψ (w ω) (t + 1) (w ω t) = Φ (w ω) t := fun ω t => by
    by_cases ht : t < N
    · obtain ⟨r, hr⟩ : ∃ r, N - t = r + 1 := ⟨N - t - 1, by omega⟩
      simp only [Ψ, Φ, ite_eq_left ht, hr, show N - (t + 1) = r by omega, plan, state]; abel
    · simp only [Ψ, Φ, ite_eq_right ht, show N - t = 0 by omega, show N - (t + 1) = 0 by omega, plan, sub_zero]
  have hlived : ∀ ω, Lived v ℓ β c 0 P0 θ N (Ψ (w ω)) (Φ (w ω)) (fun t a => Ψ (w ω) t a ⬝ᵥ θ) (w ω) (center v P0 S0 (Φ (w ω)) fun t => Φ (w ω) t ⬝ᵥ θ + u t ω) := fun ω =>
    ⟨hw ω, fun t a => (add_zero _).ge, fun t a => by
      rw [hj]
      by_cases ht : t < N
      · simp only [Ψ, Φ, ite_eq_left ht, state]; exact hc t ht _ a _
      · simp only [Ψ, Φ, ite_eq_right ht, show N - t = 0 by omega, show N - (t + 1) = 0 by omega, plan, zero_dotProduct, sub_zero, zero_add]; exact hc0,
      fun a => by simp only [Ψ, Nat.sub_self, plan]⟩
  have hn : Noisy Pr ℱ v θ (fun ω => Φ (w ω)) fun ω t => Φ (w ω) t ⬝ᵥ θ + u t ω := noisy_of_indep (fun t => ℱ.le t) mΦ (fun t => (mu t).mono (ℱ.le _) le_rfl) ind law
  have hjump : ∀ ω t, jump (Ψ (w ω)) (Φ (w ω)) (w ω) t = 0 := fun ω t => sub_eq_zero.2 (hj ω t)
  refine ⟨w, mw, hlived, hjump, hn, ?_⟩
  have hΦ : ∀ h t, Φ h t ⬝ᵥ Φ h t ≤ L ∧ Φ h t ⬝ᵥ P0 *ᵥ Φ h t ≤ X := fun h t => by
    simp only [Φ]; split_ifs
    · exact ⟨hL _ _ _, hX _ _ _⟩
    · exact ⟨by simpa using hL0, by simpa using (form_nonneg hP _).trans (hX t z0 (h t))⟩
  have := life_likely (Pr := Pr) (ℱ := ℱ) (𝒢 := ℱ) (S0 := S0) (θ := θ) (ℓ := ℓ) (β := β) (c := c) (ζ := 0) (η := 0) (X := X) (L := L) (N := N) (e := fun _ _ => 0) (fun _ => le_rfl) mΦ (fun t => (mΦ t).mono (ℱ.mono t.le_succ) le_rfl)
    (fun t => ((mΦ t).mono (ℱ.mono t.le_succ) le_rfl |> fun h => (by let _ : MeasurableSpace Ω := ℱ (t + 1); exact (meas_dot h measurable_const).add (mu t)))) hv hP hn hδ hℓ le_rfl (by simp) hL0 (fun ω t => (hΦ _ t).1) (fun ω t => (hΦ _ t).2)
    (by simpa using hβ) (fun ω => by simpa using hlived ω)
  refine le_trans (measure_mono ?_) this
  intro ω hω
  by_contra hno
  refine hω fun a D hD0 hD => ?_
  have h := not_not.1 hno
  have h1 := h a D hD0 (by simpa using hD)
  have h2 : jumps v ℓ β P0 θ (Ψ (w ω)) (Φ (w ω)) (w ω) N = 0 := by simp [jumps, hjump, width]
  rw [h2] at h1
  have h3 : ∀ t, Φ (w ω) t ⬝ᵥ θ - (Φ (w ω) t ⬝ᵥ θ + u t ω) = -u t ω := fun t => by ring
  simp only [add_zero, h3] at h1
  exact h1

end Noise

/-! ### Without broken promises: wants that stay as they are -/

section Still
variable {k W : Type*} [Fintype k] [DecidableEq k] {v ℓ β X c : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {N : ℕ} {φ : ℕ → k → ℝ} {w : ℕ → W} {S : ℕ → k → ℝ}

/-- **No promise is broken by a want that stays as it is.** If want `a` pays `x a ⬝ᵥ θ` in every episode, the loss is that of a linear bandit, and the term with broken promises of `life` is not needed. -/
theorem life_still (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) {x : W → k → ℝ} (pick : ∀ t < N, ∀ a, claim β (cov v P0 φ) S (fun t a => ((N : ℝ) - t) • x a) (fresh v ℓ P0 φ t) t a ≤
    claim β (cov v P0 φ) S (fun t a => ((N : ℝ) - t) • x a) (fresh v ℓ P0 φ t) t (w t)) (sure : Sure β (cov v P0 φ) S θ N) (hφ : ∀ t < N, φ t = x (w t)) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (r : ℕ → ℝ) (a : W) :
    N * (x a ⬝ᵥ θ) - ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, (φ t ⬝ᵥ θ - r t) + 2 * β * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) := by
  have hw := mul_le_mul_of_nonneg_left (widths (φ := φ) hv hP hℓ hX N) (by positivity : 0 ≤ 2 * β)
  have key : ∀ t ∈ range N, x a ⬝ᵥ θ - φ t ⬝ᵥ θ ≤ 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) := fun t ht => by
    have ht := mem_range.1 ht
    have hr : (0 : ℝ) < N - t := sub_pos.2 (by exact_mod_cast ht)
    have h1 := pick t ht a
    set s := fresh v ℓ P0 φ t
    have hs : s ≤ N := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht.le
    have e : ∀ b, claim β (cov v P0 φ) S (fun t a => ((N : ℝ) - t) • x a) s t b = ((N : ℝ) - t) * (x b ⬝ᵥ S s + β * width (cov v P0 φ s) (x b)) := fun b => by
      have : width (cov v P0 φ s) (((N : ℝ) - t) • x b) = ((N : ℝ) - t) * width (cov v P0 φ s) (x b) := by
        rw [width, width, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hr.le]
      simp only [claim, this, smul_dotProduct, smul_eq_mul]; ring
    rw [e, e] at h1
    have h2 := le_of_mul_le_mul_left h1 hr
    have h3 := (abs_le.1 (sure s hs (x a))).1
    have h4 := (abs_le.1 (sure s hs (x (w t)))).2
    rw [dotProduct_sub] at h3 h4
    rw [hφ t ht]; linarith
  have h := sum_le_sum key
  rw [sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum] at h
  rw [sum_sub_distrib]; linarith
end Still

/-! ### Surprises with mean zero -/

section Signed
variable {W : Type*} {U : ℕ → ℕ → W → ℝ} {V : ℕ → W → ℝ} {w : ℕ → W} {τ : ℕ → ℕ} {g err mean : ℕ → ℝ} {c ζ : ℝ}

/-- What the phase that ends with episode `t` gained by luck, if it lost: the sum of the surprises over the phase, if negative. -/
noncomputable def unlucky (τ : ℕ → ℕ) (m : ℕ → ℝ) (t : ℕ) : ℝ := if τ (t + 1) = t + 1 then max 0 (-∑ u ∈ Ico (τ t) (t + 1), m u) else 0

/-- `phases` with surprises `m` of either sign. They enter with their sign, and once per phase with what the phase lost by them. -/
theorem phases_signed (a : W) (h0 : τ 0 = 0) (hle : ∀ t, τ t ≤ t) (hτ : ∀ t, τ (t + 1) = τ t ∨ τ (t + 1) = t + 1) {N : ℕ} {m : ℕ → ℝ} (pick : ∀ t b, U (τ t) t b ≤ U (τ t) t (w t))
    (step : ∀ t < N, U (τ t) t (w t) - U (τ t) (t + 1) (w t) ≤ g t + err t + m t) (start : ∀ t ≤ N, τ t = t → V t a ≤ U t t a + ζ) (wait : ∀ t, V t a - V (t + 1) a ≤ g t + c) (he : ∀ t, 0 ≤ err t) :
    V 0 a - ∑ t ∈ range N, g t ≤ U (τ N) N (w N) + ζ + ∑ t ∈ range N, err t + ∑ t ∈ range N, m t + ∑ t ∈ range N, unlucky τ m t + ∑ t ∈ range N, broken U V w τ c ζ a t := by
  have key : ∀ t ≤ N, ∃ B F, B + F ≤ ∑ u ∈ range t, err u + ∑ u ∈ range t, m u + ∑ u ∈ range t, unlucky τ m u + ∑ u ∈ range t, broken U V w τ c ζ a u ∧ ∑ u ∈ Ico (τ t) t, m u ≤ F ∧
      V 0 a - V t a - ∑ u ∈ range t, g u ≤ B + ((t : ℝ) - τ t) * c ∧ V 0 a - ∑ u ∈ range t, g u ≤ B + F + ζ + U (τ t) t (w t) := by
    intro t
    induction t with
    | zero =>
      intro ht
      have h1 := start 0 ht h0
      have h2 := pick 0 a
      rw [h0] at h2
      exact ⟨0, 0, by simp, by simp [h0], by simp [h0], by simp only [range_zero, sum_empty, h0]; linarith⟩
    | succ t ih =>
      intro ht
      obtain ⟨B, F, h1, hF, h2, h3⟩ := ih (by omega)
      have hs := step t (by omega)
      have hw := wait t
      have h7 : ∑ u ∈ Ico (τ t) (t + 1), m u = ∑ u ∈ Ico (τ t) t, m u + m t := sum_Ico_succ_top (hle t) _
      rw [sum_range_succ, sum_range_succ m, sum_range_succ (unlucky τ m), sum_range_succ (broken U V w τ c ζ a), sum_range_succ g]
      by_cases hn : τ (t + 1) = t + 1
      · have hb : broken U V w τ c ζ a t = min (((t + 1 : ℕ) - (τ t : ℕ) : ℝ) * c) (U (τ t) (t + 1) (w t) - V (t + 1) a + ζ) := ite_eq_left hn
        have hu : unlucky τ m t = max 0 (-∑ u ∈ Ico (τ t) (t + 1), m u) := ite_eq_left hn
        have u1 := le_max_left 0 (-∑ u ∈ Ico (τ t) (t + 1), m u)
        have u2 := le_max_right 0 (-∑ u ∈ Ico (τ t) (t + 1), m u)
        rw [← hu] at u1 u2; rw [h7] at u2
        have h4 := start (t + 1) ht hn
        have h5 := pick (t + 1) a
        rw [hn] at h5 ⊢
        have h6 : V 0 a - V (t + 1) a - (∑ u ∈ range t, g u + g t) ≤ B + F + err t + m t + unlucky τ m t + broken U V w τ c ζ a t := by
          rw [hb]
          rcases min_cases (((t + 1 : ℕ) - (τ t : ℕ) : ℝ) * c) (U (τ t) (t + 1) (w t) - V (t + 1) a + ζ) with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e]
          · have := he t; push_cast; linarith
          · linarith
        refine ⟨B + F + err t + m t + unlucky τ m t + broken U V w τ c ζ a t, 0, by linarith, by simp, by simpa using h6, by linarith⟩
      · have e := (hτ t).resolve_right hn
        have hb : broken U V w τ c ζ a t = 0 := ite_eq_right hn
        have hu : unlucky τ m t = 0 := ite_eq_right hn
        have h5 := pick (t + 1) (w t)
        rw [e] at h5 ⊢
        rw [hb, hu]
        refine ⟨B, F + err t + m t, by linarith, by rw [h7]; have := he t; linarith, by push_cast; linarith, by linarith⟩
  obtain ⟨B, F, h1, -, -, h3⟩ := key N le_rfl
  linarith
end Signed

section Surprise
variable {k W : Type*} [Fintype k] [DecidableEq k] {v ℓ β X c ζ : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {N : ℕ} {ψ : ℕ → W → k → ℝ} {φ : ℕ → k → ℝ} {V : ℕ → W → ℝ} {w : ℕ → W} {S : ℕ → k → ℝ}

/-- The width is convex: it falls by at most a linear function of the surprise `j`, whose factor is known before `j`. -/
lemma width_convex {P : Matrix k k ℝ} (hP : P.PosDef) (x j : k → ℝ) : width P x - (x ⬝ᵥ P *ᵥ j) / width P x ≤ width P (x - j) := by
  have h0 : 0 ≤ width P x := Real.sqrt_nonneg _
  have hsq : ∀ z, width P z ^ 2 = z ⬝ᵥ P *ᵥ z := fun z => Real.sq_sqrt (form_nonneg hP z)
  rcases h0.eq_or_lt with h | h
  · rw [← h, div_zero, sub_zero]; exact Real.sqrt_nonneg _
  have h1 : x ⬝ᵥ P *ᵥ (x - j) ≤ width P x * width P (x - j) := by
    rw [width, width, ← Real.sqrt_mul (form_nonneg hP x)]
    exact Real.le_sqrt_of_sq_le (form_sq_le hP x (x - j))
  rw [mulVec_sub, dotProduct_sub, ← hsq x] at h1
  rw [sub_le_iff_le_add, ← sub_le_iff_le_add', le_div_iff₀ h]
  nlinarith

/-- What a surprise in the growth of the followed want is worth to the claim: linear in the surprise, with factors known before it. -/
noncomputable def luck (v ℓ β : ℝ) (P0 : Matrix k k ℝ) (S : ℕ → k → ℝ) (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (w : ℕ → W) (t : ℕ) : ℝ :=
  jump ψ φ w t ⬝ᵥ S (fresh v ℓ P0 φ t) + β * ((ψ t (w t) - φ t) ⬝ᵥ cov v P0 φ (fresh v ℓ P0 φ t) *ᵥ jump ψ φ w t / width (cov v P0 φ (fresh v ℓ P0 φ t)) (ψ t (w t) - φ t))

/-- **Surprises are not charged by their width.** `life` with the term `jumps` replaced by the sum of `luck`, each linear in its surprise with a factor known before it, and, once per phase, by what the phase lost by luck. If the surprises have mean zero given what was known, so has `luck`. -/
theorem life_luck (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (pick : ∀ t a, claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t a ≤ claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t (w t))
    (close : ∀ t a, V t a ≤ ψ t a ⬝ᵥ θ + ζ) (wait : ∀ t a, V t a - V (t + 1) a ≤ φ t ⬝ᵥ θ + c) (last : ∀ a, ψ N a = 0) (sure : Sure β (cov v P0 φ) S θ N) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (r : ℕ → ℝ) (a : W) :
    V 0 a - ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, (φ t ⬝ᵥ θ - r t) + ζ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) + ∑ t ∈ range N, luck v ℓ β P0 S ψ φ w t
      + ∑ t ∈ range N, unlucky (fresh v ℓ P0 φ) (luck v ℓ β P0 S ψ φ w) t + ∑ t ∈ range N, broken (claim β (cov v P0 φ) S ψ) V w (fresh v ℓ P0 φ) c ζ a t := by
  have hw := widths (φ := φ) hv hP hℓ hX N
  have hp := phases_signed (U := claim β (cov v P0 φ) S ψ) (V := V) (w := w) (τ := fresh v ℓ P0 φ) (g := fun t => φ t ⬝ᵥ θ) (N := N) (m := luck v ℓ β P0 S ψ φ w)
    (err := fun t => 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t)) (c := c) (ζ := ζ) a rfl (fresh_le hv hP) (fresh_or hv hP) pick (fun t ht => ?_) (fun t ht _ => ?_) (fun t => wait t a) (fun t => by unfold width; positivity)
  · have e : claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ N) N (w N) = 0 := by simp [claim, last, width]
    rw [e, ← mul_sum] at hp
    have := mul_le_mul_of_nonneg_left hw (by positivity : 0 ≤ 2 * β)
    rw [sum_sub_distrib]
    linarith
  · unfold luck
    set s := fresh v ℓ P0 φ t
    have hs := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht.le
    have h1 := (abs_le.1 (sure s hs (φ t))).2
    have hC := cov_pos (φ := φ) hv hP s
    have e : ψ (t + 1) (w t) = ψ t (w t) - φ t - jump ψ φ w t := by rw [jump]; abel
    have h2 := mul_le_mul_of_nonneg_left (width_tri hC (ψ t (w t)) (ψ t (w t) - φ t)) hβ
    have h4 := mul_le_mul_of_nonneg_left (width_convex hC (ψ t (w t) - φ t) (jump ψ φ w t)) hβ
    rw [sub_sub_cancel] at h2
    rw [dotProduct_sub] at h1
    simp only [claim]
    rw [e, sub_dotProduct, sub_dotProduct]
    linarith
  · have h1 := (abs_le.1 (sure t ht (ψ t a))).1
    have h2 := close t a
    rw [dotProduct_sub] at h1
    simp only [claim]; linarith
end Surprise
section WallLots
variable {M : ℕ}

lemma earned_good (rule : List (Bool × ℝ) → Bool) (n : ℕ) : earned M true rule n = (n - tries (lived M true rule n)) / 2 + ((tries (lived M true rule n) - M : ℕ) : ℝ) ∧ tries (lived M true rule n) ≤ n := by
  induction n with
  | zero => simp [earned, lived, tries]
  | succ n ih =>
    have h : earned M true rule (n + 1) = pays M true (tries (lived M true rule n)) (rule (lived M true rule n)) + earned M true rule n := by simp [earned, lived]
    rw [h, ih.1, lived, tries_cons]
    cases rule (lived M true rule n) with
    | false => refine ⟨?_, by simpa using ih.2.trans n.le_succ⟩; simp [pays]; ring
    | true =>
      refine ⟨?_, by simpa using ih.2⟩
      by_cases hk : M ≤ tries (lived M true rule n)
      · have : tries (lived M true rule n) + 1 - M = tries (lived M true rule n) - M + 1 := by omega
        simp [pays, hk, this]; ring
      · have e1 : tries (lived M true rule n) + 1 - M = 0 := by omega
        have e2 : tries (lived M true rule n) - M = 0 := by omega
        simp [pays, hk, e1, e2]

/-- **The wall stands with lots**, with `M / 3` for `M / 2`: whatever lots a rule draws, in one of the two worlds it loses on average at least `M / 3` to one of the two wants. -/
theorem wall_lots (M : ℕ) {Ξ : Type*} [Fintype Ξ] {p : Ξ → ℝ} (hp : ∀ ξ, 0 ≤ p ξ) (hp1 : ∑ ξ, p ξ = 1) (rule : Ξ → List (Bool × ℝ) → Bool) :
    ∃ good b, ∑ ξ, p ξ * earned M good (rule ξ) (4 * M) + M / 3 ≤ earned M good (fun _ => b) (4 * M) := by
  let k : Ξ → ℕ := fun ξ => tries (lived M false (rule ξ) (4 * M))
  have hM : (0 : ℝ) ≤ M := Nat.cast_nonneg M
  have hf : ∀ ξ, earned M false (rule ξ) (4 * M) + (if k ξ ≤ M then 0 else (M : ℝ) / 2) ≤ 2 * M := fun ξ => by
    rw [earned_false]; split_ifs with h
    · have : (0 : ℝ) ≤ tries (lived M false (rule ξ) (4 * M)) := Nat.cast_nonneg _
      push_cast; linarith
    · have : (M : ℝ) ≤ tries (lived M false (rule ξ) (4 * M)) := by exact_mod_cast (not_le.1 h).le
      push_cast; linarith
  have ht : ∀ ξ, earned M true (rule ξ) (4 * M) + (if k ξ ≤ M then (M : ℝ) else 0) ≤ 3 * M := fun ξ => by
    split_ifs with h
    · have : earned M true (rule ξ) (4 * M) = earned M false (rule ξ) (4 * M) := by rw [earned, same _ _ h, ← earned]
      have h2 := hf ξ; rw [ite_eq_left h] at h2; linarith
    · obtain ⟨h1, h2⟩ := earned_good (M := M) (rule ξ) (4 * M)
      rw [h1]
      have h4 : (tries (lived M true (rule ξ) (4 * M)) : ℝ) ≤ 4 * M := by exact_mod_cast h2
      rcases le_total M (tries (lived M true (rule ξ) (4 * M))) with h3 | h3
      · rw [Nat.cast_sub h3]; push_cast; linarith
      · rw [Nat.sub_eq_zero_of_le h3]; push_cast; have : (0 : ℝ) ≤ tries (lived M true (rule ξ) (4 * M)) := Nat.cast_nonneg _; linarith
  let P : ℝ := ∑ ξ, if k ξ ≤ M then p ξ else 0
  have hF : ∑ ξ, p ξ * earned M false (rule ξ) (4 * M) + (1 - P) * (M / 2) ≤ 2 * M := by
    calc _ = ∑ ξ, p ξ * (earned M false (rule ξ) (4 * M) + (if k ξ ≤ M then 0 else (M : ℝ) / 2)) := by
          rw [← hp1, ← sum_sub_distrib, sum_mul, ← sum_add_distrib]; refine sum_congr rfl fun ξ _ => ?_; split_ifs <;> ring
      _ ≤ ∑ ξ, p ξ * (2 * M) := sum_le_sum fun ξ _ => mul_le_mul_of_nonneg_left (hf ξ) (hp ξ)
      _ = _ := by rw [← sum_mul, hp1, one_mul]
  have hT : ∑ ξ, p ξ * earned M true (rule ξ) (4 * M) + P * M ≤ 3 * M := by
    calc _ = ∑ ξ, p ξ * (earned M true (rule ξ) (4 * M) + (if k ξ ≤ M then (M : ℝ) else 0)) := by
          simp only [P]; rw [sum_mul, ← sum_add_distrib]; refine sum_congr rfl fun ξ _ => ?_; split_ifs <;> ring
      _ ≤ ∑ ξ, p ξ * (3 * M) := sum_le_sum fun ξ _ => mul_le_mul_of_nonneg_left (ht ξ) (hp ξ)
      _ = _ := by rw [← sum_mul, hp1, one_mul]
  rcases le_total (1 / 3) P with h | h
  · refine ⟨true, true, ?_⟩
    rw [(earned_true _).2, show 4 * M - M = 3 * M by omega]
    have := mul_le_mul_of_nonneg_right h hM; push_cast; linarith
  · refine ⟨false, false, ?_⟩
    have h3 : ∀ n, tries (lived M false (fun _ => false) n) = 0 := fun n => by
      induction n with
      | zero => rfl
      | succ n ih => rw [lived, tries_cons, ih]; rfl
    rw [earned_false (fun _ => false), h3]
    have := mul_le_mul_of_nonneg_right h (by linarith : 0 ≤ (M : ℝ) / 2); push_cast; linarith
end WallLots
end Bamdp.LifeList

#print axioms Bamdp.LifeList.noisy_lived
#print axioms Bamdp.LifeList.rule_noisy
#print axioms Bamdp.LifeList.life_still
#print axioms Bamdp.LifeList.life_luck

#print axioms Bamdp.LifeList.wall_lots
