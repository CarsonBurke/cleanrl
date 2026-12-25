import BamdpBalance

/-!
# Outcomes on a tape

Give every behaviour a list of outcomes drawn before play starts: try `i` of behaviour `a` shows entry `(a, i)`. Any plan can be played on the
same tape, so two plans can be compared draw by draw. `mean_cost`: what a plan loses on the tape, on average, is what the exact value recursion says
it loses. `mean_known`: after the counts `c`, the memory's prediction is right on every event that outcomes within `c` decide. Behaviours have the same
features in every state (`hx` below); the features are otherwise arbitrary, so one behaviour's outcomes may tell about another's.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
set_option linter.unusedSectionVars false
namespace Bamdp

lemma bayes_density {Θ S Z O A : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace O] [MeasurableSpace A]
    {ν : Measure Θ} {μ : Measure O} [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A) (z : Z) (a : A) {H : Θ → O → ℝ≥0∞}
    (hH : Measurable fun q : Θ × O => H q.1 q.2) :
    ∫⁻ θ, ENNReal.ofReal (D.belief z θ) * ∫⁻ o, ENNReal.ofReal (D.lik θ (D.phys z) a o) * H θ o ∂μ ∂ν =
      ∫⁻ o, ENNReal.ofReal (D.pred z a o) * ∫⁻ θ, ENNReal.ofReal (D.belief (D.upd z a o) θ) * H θ o ∂ν ∂μ := by
  have hl : Measurable fun q : Θ × O => D.lik q.1 (D.phys z) a q.2 :=
    D.lik_meas.comp (f := fun q : Θ × O => ((q.1, (D.phys z, a)), q.2)) ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hb : Measurable (D.belief z) := D.belief_meas.comp (measurable_const.prodMk measurable_id)
  have hp : Measurable fun o => D.pred z a o := D.pred_meas.comp (f := fun o => ((z, a), o)) (measurable_const.prodMk measurable_id)
  have hbu : Measurable fun q : O × Θ => D.belief (D.upd z a q.1) q.2 :=
    D.belief_meas.comp (((D.upd_meas' z a).comp measurable_fst).prodMk measurable_snd)
  calc _ = ∫⁻ θ, ∫⁻ o, ENNReal.ofReal (D.pred z a o) * (ENNReal.ofReal (D.belief (D.upd z a o) θ) * H θ o) ∂μ ∂ν := by
        refine lintegral_congr fun θ => ?_
        rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        refine lintegral_congr fun o => ?_
        rw [← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (D.belief_nonneg _ _), ← ENNReal.ofReal_mul (D.pred_nonneg _ _ _), D.bayes]
    _ = ∫⁻ o, ∫⁻ θ, ENNReal.ofReal (D.pred z a o) * (ENNReal.ofReal (D.belief (D.upd z a o) θ) * H θ o) ∂ν ∂μ :=
        lintegral_lintegral_swap ((hp.comp measurable_snd).ennreal_ofReal.mul ((hbu.comp measurable_swap).ennreal_ofReal.mul hH)).aemeasurable
    _ = _ := lintegral_congr fun o => lintegral_const_mul' _ _ ENNReal.ofReal_ne_top

namespace Gaussian

section PiUpdate
variable {ι O : Type*} [Fintype ι] [DecidableEq ι] [MeasurableSpace O]

/-- Independent draws: one of them may be drawn separately and put in place. -/
lemma lintegral_pi_update (μ : ι → Measure O) [∀ i, IsProbabilityMeasure (μ i)] (j : ι) {g : (ι → O) → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ e, g e ∂Measure.pi μ = ∫⁻ o, ∫⁻ e, g (Function.update e j o) ∂Measure.pi μ ∂μ j := by
  have mu : Measurable fun p : O × (ι → O) => Function.update p.2 j p.1 := by
    refine measurable_pi_iff.2 fun i => ?_
    by_cases h : i = j
    · subst h; simpa using measurable_fst
    · simp only [Function.update_of_ne h]; exact (measurable_pi_apply i).comp measurable_snd
  have e : ((μ j).prod (Measure.pi μ)).map (fun p => Function.update p.2 j p.1) = Measure.pi μ := by
    refine (Measure.pi_eq fun s hs => ?_).symm
    have h1 : (fun p : O × (ι → O) => Function.update p.2 j p.1) ⁻¹' Set.univ.pi s = s j ×ˢ Set.univ.pi (Function.update s j Set.univ) := by
      ext p
      simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, forall_true_left, Set.mem_prod]
      constructor
      · intro h
        refine ⟨by simpa using h j, fun i => ?_⟩
        by_cases hi : i = j
        · subst hi; simp
        · simpa [Function.update_of_ne hi] using h i
      · rintro ⟨h2, h3⟩ i
        by_cases hi : i = j
        · subst hi; simpa using h2
        · simpa [Function.update_of_ne hi] using h3 i
    rw [Measure.map_apply mu (MeasurableSet.univ_pi hs), h1, Measure.prod_prod, Measure.pi_pi, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j),
      ← Finset.mul_prod_erase Finset.univ (fun i => μ i (s i)) (Finset.mem_univ j), Function.update_self, measure_univ, one_mul]
    congr 1
    exact Finset.prod_congr rfl fun i hi => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
  conv_lhs => rw [← e]
  rw [lintegral_map hg mu, lintegral_prod (fun p : O × (ι → O) => g (Function.update p.2 j p.1)) (hg.comp mu).aemeasurable]

end PiUpdate

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ}

/-- Law of the noise of one outcome. -/
noncomputable def hiss (m : Type*) [Fintype m] (v : ℝ) : Measure (m → ℝ) := volume.withDensity fun e => ENNReal.ofReal (∏ j, Belief.normal 0 v (e j))

lemma hiss_meas {v : ℝ} : Measurable fun e : m → ℝ => ENNReal.ofReal (∏ j, Belief.normal 0 v (e j)) :=
  (Finset.measurable_prod _ fun j _ => meas_normal measurable_const measurable_const (measurable_pi_apply j)).ennreal_ofReal

lemma hiss_prob {v : ℝ} (hv : 0 < v) : IsProbabilityMeasure (hiss m v) := ⟨by
  have h := Belief.lik_integral (φ := (0 : Unit → ℝ)) hv (0 : m → Unit → ℝ)
  have e : (Belief.lik v (0 : Unit → ℝ) (0 : m → Unit → ℝ)) = fun e => ∏ j, Belief.normal 0 v (e j) := by funext e; simp [Belief.lik]
  rw [e] at h
  rw [hiss, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal h.1
    (Filter.Eventually.of_forall fun e => Finset.prod_nonneg fun _ _ => normal_nonneg _ _ _), h.2, ENNReal.ofReal_one]⟩

/-- An outcome is the predicted pay plus noise. -/
lemma lintegral_hiss {v : ℝ} (φ : k → ℝ) (W : m → k → ℝ) {h : (m → ℝ) → ℝ≥0∞} (hh : Measurable h) :
    ∫⁻ e, h (fun j => φ ⬝ᵥ W j + e j) ∂hiss m v = ∫⁻ y, ENNReal.ofReal (Belief.lik v φ W y) * h y := by
  have ms : Measurable fun e : m → ℝ => (fun j => φ ⬝ᵥ W j + e j) := measurable_pi_iff.2 fun j => (measurable_pi_apply j).const_add _
  rw [hiss, lintegral_withDensity_eq_lintegral_mul _ hiss_meas (g := fun e => h fun j => φ ⬝ᵥ W j + e j) (hh.comp ms)]
  rw [← lintegral_add_left_eq_self (fun y => ENNReal.ofReal (Belief.lik v φ W y) * h y) (fun j => φ ⬝ᵥ W j)]
  refine lintegral_congr fun e => ?_
  have e1 : Belief.lik v φ W ((fun j => φ ⬝ᵥ W j) + e) = ∏ j, Belief.normal 0 v (e j) :=
    Finset.prod_congr rfl fun j _ => by simp [Belief.normal]
  rw [e1]; rfl

/-- Outcomes of all tries, `y (a, i)` for try `i` of behaviour `a`, in world `W` with noise `e`. -/
def tape (x : A → k → ℝ) (W : m → k → ℝ) (e : A × Fin N → m → ℝ) : A × Fin N → m → ℝ := fun i j => x i.1 ⬝ᵥ W j + e i j

lemma tape_meas (x : A → k → ℝ) : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => tape x p.1 p.2 := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  exact (meas_dot measurable_const ((measurable_pi_apply j).comp measurable_fst)).add
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd))

/-- Mean, under the belief `z`, of a function of the world and of all outcomes. -/
noncomputable def mean (G : Setup S A k m) (x : A → k → ℝ) (N : ℕ) (z : Mem S k m) (f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞) : ℝ≥0∞ :=
  ∫⁻ W, ENNReal.ofReal ((model G).belief z W) * ∫⁻ e, f W (tape x W e) ∂Measure.pi fun _ => hiss m G.v

lemma put_meas (x : A → k → ℝ) (j : A × Fin N) :
    Measurable fun q : ((m → k → ℝ) × (m → ℝ)) × (A × Fin N → m → ℝ) => Function.update (tape x q.1.1 q.2) j q.1.2 := by
  refine measurable_pi_iff.2 fun i => ?_
  by_cases h : i = j
  · subst h; simpa using measurable_fst.snd
  · simp only [Function.update_of_ne h]
    exact (measurable_pi_apply i).comp ((tape_meas x).comp (measurable_fst.fst.prodMk measurable_snd))

/-- Average over the noise once the outcome of try `j` is set to `y`. -/
noncomputable def rest (x : A → k → ℝ) (v : ℝ) (j : A × Fin N) (f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞) (W : m → k → ℝ) (y : m → ℝ) : ℝ≥0∞ :=
  ∫⁻ e, f W (Function.update (tape x W e) j y) ∂Measure.pi fun _ : A × Fin N => hiss m v

lemma rest_meas (hv : 0 < G.v) (j : A × Fin N) {f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞}
    (hf : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => f p.1 p.2) :
    Measurable fun q : (m → k → ℝ) × (m → ℝ) => rest x G.v j f q.1 q.2 := by
  haveI := hiss_prob (m := m) hv
  exact Measurable.lintegral_prod_right' (f := fun q : ((m → k → ℝ) × (m → ℝ)) × (A × Fin N → m → ℝ) => f q.1.1 (Function.update (tape x q.1.1 q.2) j q.1.2))
      (hf.comp (measurable_fst.fst.prodMk (put_meas x j)))

lemma rest_first (hv : 0 < G.v) (W : m → k → ℝ) (j : A × Fin N) {f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞}
    (hf : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => f p.1 p.2) :
    ∫⁻ e, f W (tape x W e) ∂(Measure.pi fun _ : A × Fin N => hiss m G.v) =
      ∫⁻ y, ENNReal.ofReal (Belief.lik G.v (x j.1) W y) * rest x G.v j f W y := by
  haveI := hiss_prob (m := m) hv
  have h1 : Measurable fun e : A × Fin N → m → ℝ => f W (tape x W e) :=
    hf.comp (measurable_const.prodMk ((tape_meas x).comp (measurable_const.prodMk measurable_id)))
  have e : ∀ o e, tape (N := N) x W (Function.update e j o) = Function.update (tape x W e) j fun l => x j.1 ⬝ᵥ W l + o l := by
    intro o e; funext i
    by_cases h : i = j
    · subst h; funext l; simp [tape]
    · funext l; simp [tape, Function.update_of_ne h]
  have h2 : Measurable (rest x G.v j f W) := (rest_meas hv j hf).comp (measurable_const.prodMk measurable_id)
  rw [← lintegral_hiss (x j.1) W h2, lintegral_pi_update (fun _ : A × Fin N => hiss m G.v) j h1]
  simp only [e, rest]

/-- **One outcome first.** Draw the outcome of one try from the prediction, update the belief, and put it in its place among the rest. -/
theorem mean_first (hx : ∀ s a, G.φ s a = x a) (z : Mem S k m) (j : A × Fin N) {f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞}
    (hf : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => f p.1 p.2) :
    mean G x N z f = ∫⁻ y, ENNReal.ofReal ((model G).pred z j.1 y) * mean G x N ((model G).upd z j.1 y) fun W Y => f W (Function.update Y j y) := by
  have e : ∀ W y, (model G).lik W ((model G).phys z) j.1 y = Belief.lik G.v (x j.1) W y := fun W y => by rw [← hx z.1 j.1]; rfl
  have h := bayes_density (model G) z j.1 (rest_meas (x := x) G.v_pos j hf)
  simp only [e] at h
  simp only [mean, rest_first G.v_pos _ j hf]
  exact h

end Gaussian

namespace Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ} {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P]

/-- Outcome `i` of behaviour `a` on the tape. -/
def rd (y : A × Fin N → m → ℝ) (a : A) (i : ℕ) : m → ℝ := if h : i < N then y (a, ⟨i, h⟩) else 0

/-- Memory, plan and counts. -/
abbrev Stage (S A k m P : Type*) [Fintype k] [DecidableEq k] := Mem S k m × P × (A → ℕ)

/-- One step of a plan with `n` steps left whose outcome is `o`. -/
noncomputable def stage (G : Setup S A k m) (F : Plans P (Mem S k m) A) (n : ℕ) (s : Stage S A k m P) (o : m → ℝ) : Stage S A k m P :=
  ((model G).upd s.1 (F.act n s.2.1 s.1) o, F.next (n - 1) s.2.1 ((model G).upd s.1 (F.act n s.2.1 s.1) o),
    s.2.2 + Pi.single (F.act n s.2.1 s.1) 1)

/-- The outcome a plan reads next. -/
def next (F : Plans P (Mem S k m) A) (n : ℕ) (s : Stage S A k m P) (y : A × Fin N → m → ℝ) : m → ℝ :=
  rd y (F.act n s.2.1 s.1) (s.2.2 (F.act n s.2.1 s.1))

/-- Where a plan stands after `t` of `n` steps on the tape `y`. -/
noncomputable def walk (G : Setup S A k m) (F : Plans P (Mem S k m) A) (n : ℕ) (s : Stage S A k m P) (y : A × Fin N → m → ℝ) : ℕ → Stage S A k m P
  | 0 => s
  | t + 1 => stage G F (n - t) (walk G F n s y t) (next F (n - t) (walk G F n s y t) y)

variable {F : Plans P (Mem S k m) A}

lemma walk_first (n : ℕ) (s : Stage S A k m P) (y : A × Fin N → m → ℝ) : ∀ t, walk G F n s y (t + 1) =
    walk G F (n - 1) (stage G F n s (next F n s y)) y t
  | 0 => rfl
  | t + 1 => by
    rw [walk, walk_first n s y t, walk, show n - (t + 1) = n - 1 - t by omega]

lemma walk_mono (n : ℕ) (s : Stage S A k m P) (y : A × Fin N → m → ℝ) (a : A) : Monotone fun t => (walk G F n s y t).2.2 a :=
  monotone_nat_of_le_succ fun t => by simp [walk, stage]

/-- A walk reads only outcomes beyond the counts it starts with. -/
lemma walk_congr_ge {n : ℕ} {s : Stage S A k m P} {y y' : A × Fin N → m → ℝ} (h : ∀ i, s.2.2 i.1 ≤ i.2 → y i = y' i) :
    ∀ t, walk G F n s y t = walk G F n s y' t
  | 0 => rfl
  | t + 1 => by
    have e : next F (n - t) (walk G F n s y t) y = next F (n - t) (walk G F n s y t) y' := by
      unfold next rd
      split_ifs with hi
      · exact h _ (walk_mono n s y _ (Nat.zero_le t))
      · rfl
    rw [walk, walk, ← walk_congr_ge h t, e]

/-- Where it stands depends only on outcomes within the counts it has reached. -/
lemma walk_congr_lt {n : ℕ} {s : Stage S A k m P} {y y' : A × Fin N → m → ℝ} :
    ∀ t, (∀ i, (i.2 : ℕ) < (walk G F n s y t).2.2 i.1 → y i = y' i) → walk G F n s y t = walk G F n s y' t
  | 0, _ => rfl
  | t + 1, h => by
    have h1 := walk_congr_lt (y := y) (y' := y') t fun i hi => h i (hi.trans_le (walk_mono n s y _ (Nat.le_succ t)))
    have e : next F (n - t) (walk G F n s y t) y = next F (n - t) (walk G F n s y t) y' := by
      unfold next rd
      split_ifs with hi
      · refine h _ ?_
        simp [walk, stage]
      · rfl
    rw [walk, walk, ← h1, e]

lemma rd_meas : Measurable fun q : (A × Fin N → m → ℝ) × (A × ℕ) => rd q.1 q.2.1 q.2.2 := by
  refine measurable_from_prod_countable_left fun i => ?_
  by_cases h : i.2 < N
  · simp only [rd, h, dite_true]; exact measurable_pi_apply (X := fun _ : A × Fin N => m → ℝ) (i.1, ⟨i.2, h⟩)
  · simp only [rd, h, dite_false]; exact measurable_const

lemma stage_act_meas (n : ℕ) : Measurable fun s : Stage S A k m P => F.act n s.2.1 s.1 :=
  (F.act_meas n).comp (measurable_snd.fst.prodMk measurable_fst)

lemma next_meas (n : ℕ) : Measurable fun q : Stage S A k m P × (A × Fin N → m → ℝ) => next F n q.1 q.2 := by
  have h1 : Measurable fun q : Stage S A k m P × (A × Fin N → m → ℝ) => F.act n q.1.2.1 q.1.1 := (stage_act_meas n).comp measurable_fst
  have h2 : Measurable fun q : (A → ℕ) × A => q.1 q.2 := measurable_of_countable _
  exact rd_meas.comp (measurable_snd.prodMk (h1.prodMk (h2.comp (measurable_fst.snd.snd.prodMk h1))))

lemma stage_meas (n : ℕ) : Measurable fun q : Stage S A k m P × (m → ℝ) => stage G F n q.1 q.2 := by
  have h1 : Measurable fun q : Stage S A k m P × (m → ℝ) => F.act n q.1.2.1 q.1.1 := (stage_act_meas n).comp measurable_fst
  have h2 : Measurable fun q : Stage S A k m P × (m → ℝ) => (model G).upd q.1.1 (F.act n q.1.2.1 q.1.1) q.2 :=
    (model G).upd_meas.comp ((measurable_fst.fst.prodMk h1).prodMk measurable_snd)
  have h3 : Measurable fun q : P × Mem S k m => F.next (n - 1) q.1 q.2 := measurable_from_prod_countable_right (F.next_meas (n - 1))
  have h4 : Measurable fun q : (A → ℕ) × A => q.1 + Pi.single q.2 1 := measurable_of_countable _
  exact h2.prodMk ((h3.comp (measurable_fst.snd.fst.prodMk h2)).prodMk (h4.comp (measurable_fst.snd.snd.prodMk h1)))

lemma walk_meas (n : ℕ) (s : Stage S A k m P) : ∀ t, Measurable fun y : A × Fin N → m → ℝ => walk G F n s y t
  | 0 => measurable_const
  | t + 1 => by
    have h := walk_meas n s t
    exact (stage_meas (n - t)).comp (h.prodMk ((next_meas (n - t)).comp (h.prodMk measurable_id)))

/-- What a try of `a` loses in the world `W`. -/
noncomputable def short (x : A → k → ℝ) (j0 : m) (a : A) (W : m → k → ℝ) : ℝ≥0∞ := ENNReal.ofReal (top x (W j0) - x a ⬝ᵥ W j0)

lemma short_meas (a : A) : Measurable (short x j0 a) := by
  have h1 : Measurable fun W : m → k → ℝ => top x (W j0) := (top_meas x).comp (measurable_pi_apply j0)
  have h2 : Measurable fun W : m → k → ℝ => x a ⬝ᵥ W j0 := meas_dot measurable_const (measurable_pi_apply j0)
  exact (h1.sub h2).ennreal_ofReal

lemma best_meas' (G : Setup S A k m) (x : A → k → ℝ) (j0 : m) : Measurable fun z : Mem S k m => best x j0 z := by
  have h : StronglyMeasurable fun q : Mem S k m × (m → k → ℝ) => (model G).belief q.1 q.2 * top x (q.2 j0) :=
    ((model G).belief_meas.mul ((top_meas x).comp ((measurable_pi_apply j0).comp measurable_snd))).stronglyMeasurable
  exact h.integral_prod_right'.measurable

lemma mean_const (z : Mem S k m) (f : (m → k → ℝ) → ℝ≥0∞) :
    mean G x N z (fun W _ => f W) = ∫⁻ W, ENNReal.ofReal ((model G).belief z W) * f W := by
  haveI := hiss_prob (m := m) G.v_pos
  simp [mean]

/-- Expected loss of a try: predicted pay of the best behaviour less that of `a`. -/
lemma mean_short (z : Mem S k m) (a : A) : mean G x N z (fun W _ => short x j0 a W) = ENNReal.ofReal (best x j0 z - paid x j0 z a) := by
  have hP := z.2.1.2
  have h1 := belief_marginal hP z.2.2 j0 (top_integrable x hP _)
  have h2 := belief_marginal hP z.2.2 j0 (lin_integrable' hP _ (x a))
  rw [mean_const]
  have e : best x j0 z - paid x j0 z a = ∫ W : m → k → ℝ, Belief.belief z.2.1.1 z.2.2 W * (top x (W j0) - x a ⬝ᵥ W j0) := by
    simp only [mul_sub]
    rw [integral_sub h1.1 h2.1, h2.2, lin_mean hP]; rfl
  have i : Integrable fun W : m → k → ℝ => Belief.belief z.2.1.1 z.2.2 W * (top x (W j0) - x a ⬝ᵥ W j0) := by
    simp only [mul_sub]; exact h1.1.sub h2.1
  rw [e, ofReal_integral_eq_lintegral_ofReal i (Filter.Eventually.of_forall fun W =>
    mul_nonneg ((model G).belief_nonneg z W) (sub_nonneg.2 (le_top x _ a)))]
  exact lintegral_congr fun W => (ENNReal.ofReal_mul ((model G).belief_nonneg z W)).symm


end Gaussian
end Bamdp

namespace Bamdp
namespace Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ} {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P] {F : Plans P (Mem S k m) A}

/-- What the plan does at step `t` of `n`. -/
noncomputable def did (G : Setup S A k m) (F : Plans P (Mem S k m) A) (n : ℕ) (s : Stage S A k m P) (y : A × Fin N → m → ℝ) (t : ℕ) : A :=
  F.act (n - t) (walk G F n s y t).2.1 (walk G F n s y t).1

lemma did_meas (n : ℕ) (s : Stage S A k m P) (t : ℕ) : Measurable fun y : A × Fin N → m → ℝ => did G F n s y t :=
  (stage_act_meas (n - t)).comp (walk_meas n s t)

lemma did_first (n : ℕ) (s : Stage S A k m P) (y : A × Fin N → m → ℝ) (t : ℕ) :
    did G F (n + 1) s y (t + 1) = did G F n (stage G F (n + 1) s (next F (n + 1) s y)) y t := by
  simp only [did, walk_first, Nat.add_sub_cancel, Nat.add_sub_add_right]

lemma mean_add (z : Mem S k m) {f g : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞} (hf : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => f p.1 p.2) :
    mean G x N z (fun W Y => f W Y + g W Y) = mean G x N z f + mean G x N z g := by
  haveI := hiss_prob (m := m) G.v_pos
  have h1 : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => f p.1 (tape x p.1 p.2) := hf.comp (measurable_fst.prodMk (tape_meas x))
  have h2 : Measurable fun W => ENNReal.ofReal ((model G).belief z W) * ∫⁻ e, f W (tape x W e) ∂Measure.pi fun _ : A × Fin N => hiss m G.v :=
    ((model G).belief_meas.comp (measurable_const.prodMk measurable_id)).ennreal_ofReal.mul h1.lintegral_prod_right'
  simp only [mean]
  rw [← lintegral_add_left h2]
  refine lintegral_congr fun W => ?_
  rw [← mul_add, ← lintegral_add_left (f := fun e => f W (tape x W e)) (h1.comp measurable_prodMk_left)]

/-- Once the outcome of the next try is set, the walk goes on from there. -/
lemma walk_put {n : ℕ} (s : Stage S A k m P) (hs : s.2.2 (F.act n s.2.1 s.1) < N) (o : m → ℝ) (Y : A × Fin N → m → ℝ) (t : ℕ) :
    next F n s (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) = o ∧
      ∀ n', walk G F n' (stage G F n s o) (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) t = walk G F n' (stage G F n s o) Y t := by
  refine ⟨by simp [next, rd, hs], fun n' => walk_congr_ge (fun i hi => ?_) t⟩
  refine Function.update_of_ne (fun h => ?_) _ _
  subst h
  simp [stage] at hi


/-- Total loss of a plan over `n` steps on the tape `Y` in world `W`. -/
noncomputable def total (G : Setup S A k m) (F : Plans P (Mem S k m) A) (x : A → k → ℝ) (j0 : m) (n : ℕ) (s : Stage S A k m P)
    (W : m → k → ℝ) (Y : A × Fin N → m → ℝ) : ℝ≥0∞ := ∑ t ∈ Finset.range n, short x j0 (did G F n s Y t) W

lemma short_did_meas (n : ℕ) (s : Stage S A k m P) (t : ℕ) :
    Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => short x j0 (did G F n s p.2 t) p.1 := by
  have ms : Measurable fun q : A × (m → k → ℝ) => short x j0 q.1 q.2 := measurable_from_prod_countable_right short_meas
  have h : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => (did G F n s p.2 t, p.1) :=
    ((did_meas n s t).comp measurable_snd).prodMk measurable_fst
  have h2 := ms.comp h
  exact h2

lemma total_meas (n : ℕ) (s : Stage S A k m P) : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => total G F x j0 n s p.1 p.2 := by
  exact Finset.measurable_sum _ fun t _ => short_did_meas n s t

lemma total_succ (n : ℕ) (s : Stage S A k m P) (W : m → k → ℝ) (Y : A × Fin N → m → ℝ) :
    total G F x j0 (n + 1) s W Y = short x j0 (F.act (n + 1) s.2.1 s.1) W + total G F x j0 n (stage G F (n + 1) s (next F (n + 1) s Y)) W Y := by
  rw [total, Finset.sum_range_succ', add_comm]
  congr 1
  exact Finset.sum_congr rfl fun t _ => by rw [did_first]

lemma total_put {n n' : ℕ} (s : Stage S A k m P) (hs : s.2.2 (F.act n s.2.1 s.1) < N) (o : m → ℝ) (W : m → k → ℝ) (Y : A × Fin N → m → ℝ) :
    total G F x j0 n' (stage G F n s (next F n s (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o))) W
      (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) = total G F x j0 n' (stage G F n s o) W Y := by
  have h := fun t => walk_put (G := G) (F := F) (n := n) s hs o Y t
  rw [(h 0).1]
  exact Finset.sum_congr rfl fun t _ => by rw [did, did, (h t).2 n']

section Value
variable (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
include hx hB hB0

lemma planV_step (n : ℕ) (z : Mem S k m) (p : P) :
    Integrable (fun y : m → ℝ => (n * best x j0 ((model G).upd z (F.act (n + 1) p z) y) -
        (model G).memory.planV (fun y => y j0) 1 F n ((model G).upd z (F.act (n + 1) p z) y) (F.next n p ((model G).upd z (F.act (n + 1) p z) y)))
        * (model G).pred z (F.act (n + 1) p z) y) ∧
      ∫ y : m → ℝ, (n * best x j0 ((model G).upd z (F.act (n + 1) p z) y) -
        (model G).memory.planV (fun y => y j0) 1 F n ((model G).upd z (F.act (n + 1) p z) y) (F.next n p ((model G).upd z (F.act (n + 1) p z) y)))
        * (model G).pred z (F.act (n + 1) p z) y =
      n * best x j0 z + paid x j0 z (F.act (n + 1) p z) - (model G).memory.planV (fun y => y j0) 1 F (n + 1) z p := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  set a := F.act (n + 1) p z with ha
  set V : Mem S k m → ℝ := fun z' => (model G).memory.planV (fun y => y j0) 1 F n z' (F.next n p z') with hV
  have mV : Measurable V := (Env.measurable_planV hr n).comp (measurable_id.prodMk (F.next_meas n p))
  have bV : ∀ z, |V z| ≤ _ := fun z => abs_le_of_env (hw.nonneg n z) (Env.planV_le_envelope (hw.envelope hr) n z _)
  have e : (model G).memory.planV (fun y => y j0) 1 F (n + 1) z p = (model G).look (fun y => y j0) 1 V z a := by
    rw [← DensityModel.look_eq]; rfl
  have hm := mean_step (j0 := j0) hx z a n 0
  have hl := look_integrable hw mV bV z a
  have e2 : ∀ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - V ((model G).upd z a y)) * (model G).pred z a y =
      (y j0 + (n * best x j0 ((model G).upd z a y) - 0)) * (model G).pred z a y - (y j0 + (1 : ℝ≥0) * V ((model G).upd z a y)) * (model G).pred z a y := by
    intro y; push_cast; ring
  refine ⟨(hm.1.sub hl).congr (Filter.Eventually.of_forall fun y => (e2 y).symm), ?_⟩
  change ∫ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - V ((model G).upd z a y)) * (model G).pred z a y = _
  simp only [e2]
  rw [integral_sub hm.1 hl, hm.2, e, DensityModel.look]; ring

lemma planV_le_best (n : ℕ) : ∀ (z : Mem S k m) (p : P), (model G).memory.planV (fun y => y j0) 1 F n z p ≤ n * best x j0 z := by
  induction n with
  | zero => intro z p; simp [Env.planV]
  | succ n ih =>
    intro z p
    have h := planV_step (j0 := j0) (F := F) hx hB hB0 n z p
    have h1 := integral_nonneg (μ := volume) fun y : m → ℝ => mul_nonneg (sub_nonneg.2 (ih ((model G).upd z (F.act (n + 1) p z) y)
      (F.next n p ((model G).upd z (F.act (n + 1) p z) y)))) ((model G).pred_nonneg z (F.act (n + 1) p z) y)
    have h2 := h.2.symm.trans_ge h1
    have h3 := paid_le_best x j0 z (F.act (n + 1) p z)
    push_cast; linarith

lemma cost_step (n : ℕ) (s : Stage S A k m P) (hj : s.2.2 (F.act (n + 1) s.2.1 s.1) < N)
    (ih : ∀ o, mean G x N (stage G F (n + 1) s o).1 (total G F x j0 n (stage G F (n + 1) s o)) =
      ENNReal.ofReal (n * best x j0 (stage G F (n + 1) s o).1 - (model G).memory.planV (fun y => y j0) 1 F n (stage G F (n + 1) s o).1 (stage G F (n + 1) s o).2.1)) :
    mean G x N s.1 (fun W Y => total G F x j0 n (stage G F (n + 1) s (next F (n + 1) s Y)) W Y) =
      ENNReal.ofReal (n * best x j0 s.1 + paid x j0 s.1 (F.act (n + 1) s.2.1 s.1) - (model G).memory.planV (fun y => y j0) 1 F (n + 1) s.1 s.2.1) := by
  have hst := planV_step (j0 := j0) (F := F) hx hB hB0 n s.1 s.2.1
  have mf : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => total G F x j0 n (stage G F (n + 1) s (next F (n + 1) s p.2)) p.1 p.2 := by
    have e : (fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => total G F x j0 n (stage G F (n + 1) s (next F (n + 1) s p.2)) p.1 p.2) =
        fun p => ∑ t ∈ Finset.range n, short x j0 (did G F (n + 1) s p.2 (t + 1)) p.1 := by
      funext p; exact Finset.sum_congr rfl fun t _ => by rw [did_first]
    rw [e]
    exact Finset.measurable_sum _ fun t _ => short_did_meas (n + 1) s (t + 1)
  rw [mean_first hx s.1 (F.act (n + 1) s.2.1 s.1, ⟨_, hj⟩) mf, ← hst.2, ofReal_integral_eq_lintegral_ofReal hst.1 (Filter.Eventually.of_forall fun y =>
    mul_nonneg (sub_nonneg.2 (planV_le_best hx hB hB0 n _ _)) ((model G).pred_nonneg _ _ _))]
  refine lintegral_congr fun o => ?_
  simp only [total_put]
  rw [mul_comm (_ - _), ENNReal.ofReal_mul ((model G).pred_nonneg _ _ _)]
  exact congrArg _ (ih o)

/-- **The tape prices a plan.** What a plan loses over the tape is what the model says it loses. -/
theorem mean_cost (n : ℕ) : ∀ s : Stage S A k m P, (∀ a, s.2.2 a + n ≤ N) →
    mean G x N s.1 (total G F x j0 n s) = ENNReal.ofReal (n * best x j0 s.1 - (model G).memory.planV (fun y => y j0) 1 F n s.1 s.2.1) := by
  induction n with
  | zero => intro s _; simp [mean, Env.planV, total]
  | succ n ih =>
    intro s hs
    have hj : s.2.2 (F.act (n + 1) s.2.1 s.1) < N := by have := hs (F.act (n + 1) s.2.1 s.1); omega
    have h2 := cost_step (x := x) (j0 := j0) (F := F) hx hB hB0 n s hj fun o => ih _ fun b => by
      have := hs b
      simp only [stage, Pi.add_apply, Pi.single_apply]
      split_ifs <;> omega
    have e0 : total G F x j0 (n + 1) s = fun (W : m → k → ℝ) (Y : A × Fin N → m → ℝ) =>
        short x j0 (F.act (n + 1) s.2.1 s.1) W + total G F x j0 n (stage G F (n + 1) s (next F (n + 1) s Y)) W Y := by
      funext W Y; exact total_succ n s W Y
    have h4 := planV_le_best (j0 := j0) (F := F) hx hB hB0 (n + 1) s.1 s.2.1
    have hst := planV_step (j0 := j0) (F := F) hx hB hB0 n s.1 s.2.1
    have h5 : 0 ≤ n * best x j0 s.1 + paid x j0 s.1 (F.act (n + 1) s.2.1 s.1) - (model G).memory.planV (fun y => y j0) 1 F (n + 1) s.1 s.2.1 := by
      rw [← hst.2]
      exact integral_nonneg fun y => mul_nonneg (sub_nonneg.2 (planV_le_best hx hB hB0 n _ _)) ((model G).pred_nonneg _ _ _)
    have h6 : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => short x j0 (F.act (n + 1) s.2.1 s.1) p.1 := (short_meas _).comp measurable_fst
    have h7 := mean_add (G := G) (x := x) (N := N) s.1 (f := fun W _ => short x j0 (F.act (n + 1) s.2.1 s.1) W)
      (g := fun W Y => total G F x j0 n (stage G F (n + 1) s (next F (n + 1) s Y)) W Y) h6
    rw [e0, h7, h2, mean_short, ← ENNReal.ofReal_add (sub_nonneg.2 (paid_le_best x j0 s.1 _)) h5]
    congr 1; push_cast; ring

end Value

/-- `g` on the tapes whose walk has counts `c` after `t` steps, else 0. -/
noncomputable def hit (G : Setup S A k m) (F : Plans P (Mem S k m) A) (c : A → ℕ) (n : ℕ) (s : Stage S A k m P) (t : ℕ)
    (g : (A × Fin N → m → ℝ) → ℝ≥0∞) (Y : A × Fin N → m → ℝ) : ℝ≥0∞ := if (walk G F n s Y t).2.2 = c then g Y else 0

/-- What the memory reached after `t` steps says a try of `b` loses. -/
noncomputable def gap (G : Setup S A k m) (F : Plans P (Mem S k m) A) (x : A → k → ℝ) (j0 : m) (b : A) (n : ℕ) (s : Stage S A k m P) (t : ℕ)
    (Y : A × Fin N → m → ℝ) : ℝ≥0∞ := ENNReal.ofReal (best x j0 (walk G F n s Y t).1 - paid x j0 (walk G F n s Y t).1 b)

lemma hit_meas (c : A → ℕ) (n : ℕ) (s : Stage S A k m P) (t : ℕ) {g : (A × Fin N → m → ℝ) → ℝ≥0∞} (hg : Measurable g) :
    Measurable (hit G F c n s t g) :=
  Measurable.ite ((walk_meas n s t).snd.snd (measurableSet_singleton c)) hg measurable_const

lemma gap_meas (b : A) (n : ℕ) (s : Stage S A k m P) (t : ℕ) : Measurable (gap (N := N) G F x j0 b n s t) := by
  have mgap : Measurable fun z : Mem S k m => ENNReal.ofReal (best x j0 z - paid x j0 z b) := ((best_meas' G x j0).sub (paid_meas b)).ennreal_ofReal
  exact mgap.comp (walk_meas n s t).fst

lemma walk_succ_put {n : ℕ} (s : Stage S A k m P) (hs : s.2.2 (F.act n s.2.1 s.1) < N) (o : m → ℝ) (Y : A × Fin N → m → ℝ) (t : ℕ) :
    walk G F n s (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) (t + 1) = walk G F (n - 1) (stage G F n s o) Y t := by
  have h := walk_put (G := G) (F := F) (n := n) s hs o Y t
  rw [walk_first, h.1, h.2]

lemma hit_put {n : ℕ} (c : A → ℕ) (s : Stage S A k m P) (hs : s.2.2 (F.act n s.2.1 s.1) < N) (o : m → ℝ) (Y : A × Fin N → m → ℝ) (t : ℕ)
    (g : (A × Fin N → m → ℝ) → ℝ≥0∞) : hit G F c n s (t + 1) g (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) =
      hit G F c (n - 1) (stage G F n s o) t (fun Y => g (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o)) Y := by
  rw [hit, hit, walk_succ_put]

lemma gap_put {n : ℕ} (b : A) (s : Stage S A k m P) (hs : s.2.2 (F.act n s.2.1 s.1) < N) (o : m → ℝ) (Y : A × Fin N → m → ℝ) (t : ℕ) :
    gap G F x j0 b n s (t + 1) (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) = gap G F x j0 b (n - 1) (stage G F n s o) t Y := by
  rw [gap, gap, walk_succ_put]

lemma hit_zero {n : ℕ} (c : A → ℕ) (s : Stage S A k m P) (hs : ¬ s.2.2 (F.act n s.2.1 s.1) < c (F.act n s.2.1 s.1)) (t : ℕ)
    (g : (A × Fin N → m → ℝ) → ℝ≥0∞) (Y : A × Fin N → m → ℝ) : hit G F c n s (t + 1) g Y = 0 := by
  refine if_neg fun e => hs ?_
  have h1 := walk_mono (G := G) (F := F) n s Y (F.act n s.2.1 s.1) (Nat.succ_le_succ (Nat.zero_le t))
  simp only [walk, stage, Nat.sub_zero, Pi.add_apply, Pi.single_eq_same] at h1
  have h2 := congrFun e (F.act n s.2.1 s.1)
  simp only [walk, stage] at h2
  simp only [Pi.add_apply] at h2
  omega

/-- `g` depends only on outcomes between the counts `d` and `c`. -/
def Within (d c : A → ℕ) (g : (A × Fin N → m → ℝ) → ℝ≥0∞) : Prop := ∀ y y', (∀ i, d i.1 ≤ i.2 → (i.2 : ℕ) < c i.1 → y i = y' i) → g y = g y'

lemma within_put {n : ℕ} {c : A → ℕ} (s : Stage S A k m P) (hs : s.2.2 (F.act n s.2.1 s.1) < N) (o : m → ℝ) {g : (A × Fin N → m → ℝ) → ℝ≥0∞}
    (hg : Within s.2.2 c g) : Within (stage G F n s o).2.2 c fun Y => g (Function.update Y (F.act n s.2.1 s.1, ⟨_, hs⟩) o) := by
  intro y y' hy
  refine hg _ _ fun i h1 h2 => ?_
  by_cases hi : i = (F.act n s.2.1 s.1, ⟨_, hs⟩)
  · subst hi; simp
  · rw [Function.update_of_ne hi, Function.update_of_ne hi]
    refine hy i ?_ h2
    simp only [stage, Pi.add_apply, Pi.single_apply]
    split_ifs with h3
    · rcases Nat.lt_or_ge (s.2.2 i.1) i.2 with h4 | h4
      · omega
      · refine absurd (Prod.ext h3 (Fin.ext ?_)) hi
        have : s.2.2 i.1 = i.2 := le_antisymm h1 h4
        rw [← this, h3]
    · omega

lemma put_meas' (j : A × Fin N) (o : m → ℝ) : Measurable fun Y : A × Fin N → m → ℝ => Function.update Y j o := by
  refine measurable_pi_iff.2 fun i => ?_
  by_cases hi : i = j
  · subst hi; simp
  · simp only [Function.update_of_ne hi]; exact measurable_pi_apply i

lemma belief_meas_at (z : Mem S k m) : Measurable ((model G).belief z) := by
  have h : Measurable fun W : m → k → ℝ => (z, W) := measurable_const.prodMk measurable_id
  have h2 := (model G).belief_meas.comp h
  exact h2

lemma belief_mass (z : Mem S k m) : ∫⁻ W, ENNReal.ofReal ((model G).belief z W) = 1 := by
  have h : Integrable ((model G).belief z) := Integrable.of_integral_ne_zero (by rw [(model G).belief_one]; exact one_ne_zero)
  rw [← ofReal_integral_eq_lintegral_ofReal h (Filter.Eventually.of_forall ((model G).belief_nonneg z)), (model G).belief_one, ENNReal.ofReal_one]

lemma known_start (b : A) (c : A → ℕ) (n : ℕ) (s : Stage S A k m P) (g : (A × Fin N → m → ℝ) → ℝ≥0∞) (hg : Within s.2.2 c g) :
    mean G x N s.1 (fun W Y => hit G F c n s 0 g Y * short x j0 b W) = mean G x N s.1 fun _ Y => hit G F c n s 0 g Y * gap G F x j0 b n s 0 Y := by
  simp only [hit, gap, walk]
  by_cases h : s.2.2 = c
  · have hg0 : ∀ Y, g Y = g 0 := fun Y => hg _ _ fun i h1 h2 => by rw [h] at h1; omega
    simp only [h, if_true, hg0]
    have e1 := mean_const (G := G) (x := x) (N := N) s.1 fun W => g 0 * short x j0 b W
    have e2 := mean_const (G := G) (x := x) (N := N) s.1 fun _ => g 0 * ENNReal.ofReal (best x j0 s.1 - paid x j0 s.1 b)
    rw [e1, e2]
    have mb := belief_meas_at (G := G) s.1
    have h1 := mean_short (G := G) (x := x) (j0 := j0) (N := N) s.1 b
    rw [mean_const] at h1
    have h2 := belief_mass (G := G) s.1
    calc _ = ∫⁻ W, g 0 * (ENNReal.ofReal ((model G).belief s.1 W) * short x j0 b W) := lintegral_congr fun W => mul_left_comm _ _ _
      _ = g 0 * ENNReal.ofReal (best x j0 s.1 - paid x j0 s.1 b) := by
        have h3 := lintegral_const_mul (μ := volume) (g 0) (mb.ennreal_ofReal.mul (short_meas (x := x) (j0 := j0) b))
        rw [← h1]; exact h3
      _ = _ := by rw [lintegral_mul_const _ mb.ennreal_ofReal, h2, one_mul]
  · simp [h, mean]

/-- **The memory is the posterior.** At counts `c`, the memory's estimate of what a try of `b` loses is right on every event that
outcomes within `c` decide. -/
theorem mean_known (hx : ∀ s a, G.φ s a = x a) (b : A) (c : A → ℕ) (hc : ∀ a, c a ≤ N) (t : ℕ) : ∀ (n : ℕ) (s : Stage S A k m P)
    (g : (A × Fin N → m → ℝ) → ℝ≥0∞), Measurable g → Within s.2.2 c g →
    mean G x N s.1 (fun W Y => hit G F c n s t g Y * short x j0 b W) = mean G x N s.1 fun _ Y => hit G F c n s t g Y * gap G F x j0 b n s t Y := by
  induction t with
  | zero => exact fun n s g _ hg => known_start b c n s g hg
  | succ t ih =>
    intro n s g mg hg
    by_cases h : s.2.2 (F.act n s.2.1 s.1) < c (F.act n s.2.1 s.1)
    · have hj : s.2.2 (F.act n s.2.1 s.1) < N := h.trans_le (hc _)
      have m1 : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => hit G F c n s (t + 1) g p.2 * short x j0 b p.1 :=
        ((hit_meas c n s (t + 1) mg).comp measurable_snd).mul ((short_meas b).comp measurable_fst)
      have m2 : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => hit G F c n s (t + 1) g p.2 * gap G F x j0 b n s (t + 1) p.2 :=
        ((hit_meas c n s (t + 1) mg).comp measurable_snd).mul ((gap_meas b n s (t + 1)).comp measurable_snd)
      rw [mean_first hx s.1 (F.act n s.2.1 s.1, ⟨_, hj⟩) m1, mean_first hx s.1 (F.act n s.2.1 s.1, ⟨_, hj⟩) m2]
      refine lintegral_congr fun o => ?_
      simp only [hit_put, gap_put]
      exact congrArg _ (ih (n - 1) (stage G F n s o) _ (mg.comp (put_meas' _ o)) (within_put s hj o hg))
    · simp only [hit_zero c s h, zero_mul]

end Gaussian

end Bamdp
#print axioms Bamdp.Gaussian.mean_cost
#print axioms Bamdp.Gaussian.mean_known
