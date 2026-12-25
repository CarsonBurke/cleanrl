import BamdpFinal

/-!
# The discounted problem without a horizon

Same worlds, memory and policies; the return is the infinite discounted sum of expected rewards. One stationary growth bound `w`
with a slack `β > γ` replaces the horizon-indexed one. Policies and tables no longer need to know the steps left.
-/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

set_option linter.unusedSectionVars false

namespace Bamdp

variable {Θ S Z X A O : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace X]
  [MeasurableSpace A] [MeasurableSpace O]

namespace Env

variable (E : Env X A O)

/-- Expected reward of step `k`. -/
noncomputable def rew (x0 : X) (π : Policy A O) (r : O → ℝ) (k : ℕ) : ℝ :=
  ∫ τ, r (τ (Fin.last k)).2 ∂(E.law x0 π (k + 1))

/-- Infinite-horizon discounted return. -/
noncomputable def disc (x0 : X) (π : Policy A O) (r : O → ℝ) (γ : ℝ≥0) : ℝ := ∑' k, (γ : ℝ) ^ k * E.rew x0 π r k

/-- A stationary growth bound: `w` dominates the reward now plus `β` times itself later. -/
structure Stationary (r : O → ℝ) (β : ℝ≥0) (w : X → ℝ) : Prop where
  meas : Measurable w
  nonneg : ∀ x, 0 ≤ w x
  integrable : ∀ x a, Integrable (fun o => |r o| + β * w (E.step x a o)) (E.obs (x, a))
  le : ∀ x a, ∫ o, (|r o| + β * w (E.step x a o)) ∂(E.obs (x, a)) ≤ w x

/-- Play the stationary rule `g`. -/
noncomputable def playS (x0 : X) (g : X → A) (hg : Measurable g) : Policy A O :=
  Policy.det (fun k h => g (E.state x0 k h)) fun k => hg.comp (E.measurable_state x0 k)

/-- Bellman error of a stationary table. -/
noncomputable def errS (r : O → ℝ) (γ : ℝ≥0) (Q : X → A → ℝ) (x : X) (a : A) : ℝ :=
  Q x a - E.backup r γ (fun x => ⨆ a, Q x a) x a

variable {E} {r : O → ℝ} {β γ : ℝ≥0} {w : X → ℝ} {x0 : X} {π : Policy A O}

lemma integral_visit_fst {F : X → ℝ} (hF : Measurable F) (k : ℕ) :
    ∫ q, F q.1 ∂(E.visit x0 π k) = ∫ h, F (E.state x0 k h) ∂(E.law x0 π k) := by
  have h1 : Measurable fun q : X × A => F q.1 := hF.comp measurable_fst
  have h2 : Measurable fun h : Hist A O k => F (E.state x0 k h) := hF.comp (E.measurable_state x0 k)
  rw [visit, integral_map (E.measurable_sa x0 k).aemeasurable h1.aestronglyMeasurable, E.integral_law_eq x0 π k h2]
  rfl

lemma Stationary.envelope (hw : E.Stationary r β w) : E.Envelope r β fun _ x => ENNReal.ofReal (w x) where
  meas _ := hw.meas.ennreal_ofReal
  step _ x a := by
    refine le_trans (le_of_eq ?_) (ENNReal.ofReal_le_ofReal (hw.le x a))
    have h0 : ∀ o, 0 ≤ |r o| + β * w (E.step x a o) := fun o =>
      add_nonneg (abs_nonneg _) (mul_nonneg (NNReal.coe_nonneg β) (hw.nonneg _))
    rw [ofReal_integral_eq_lintegral_ofReal (hw.integrable x a) (Eventually.of_forall h0)]
    refine lintegral_congr fun o => ?_
    rw [ENNReal.ofReal_add (abs_nonneg _) (mul_nonneg (NNReal.coe_nonneg β) (hw.nonneg _)),
      ENNReal.ofReal_mul (NNReal.coe_nonneg β), ENNReal.ofReal_coe_nnreal, Real.eNorm_eq_ofReal_abs]

lemma Envelope.mono {W : ℕ → X → ℝ≥0∞} (hW : E.Envelope r β W) (h : γ ≤ β) : E.Envelope r γ W where
  meas := hW.meas
  step n x a := (lintegral_mono fun o => by gcongr).trans (hW.step n x a)

/-- Along any policy, `γ ^ k` times the mean size of anything under `w` shrinks geometrically. -/
lemma Stationary.decay (hw : E.Stationary r β w) (hβ : 0 < β) {F : X → A → ℝ} (hF : Measurable fun q : X × A => F q.1 q.2)
    {c : ℝ} (hc : 0 ≤ c) (hFw : ∀ x a, |F x a| ≤ c * w x) (k : ℕ) :
    Integrable (fun q => F q.1 q.2) (E.visit x0 π k) ∧
      (γ : ℝ) ^ k * ∫ q, |F q.1 q.2| ∂(E.visit x0 π k) ≤ ((γ / β : ℝ≥0) : ℝ) ^ k * (c * w x0) := by
  have hW := hw.envelope
  have hβ' : (0 : ℝ) < β := hβ
  have iw : Integrable (fun q : X × A => w q.1) (E.visit x0 π k) :=
    hW.integrable_visit hβ (m := 0) (F := fun x _ => w x) ENNReal.ofReal_ne_top (hw.meas.comp measurable_fst)
      fun x _ => by rw [Real.eNorm_eq_ofReal_abs, abs_of_nonneg (hw.nonneg x)]
  have bw : (β : ℝ) ^ k * ∫ q, w q.1 ∂(E.visit x0 π k) ≤ w x0 := by
    have h := hW.state_le (x0 := x0) (π := π) k 0
    have e := integral_visit_fst (E := E) (x0 := x0) (π := π) hw.meas k
    have is : Integrable (fun h => w (E.state x0 k h)) (E.law x0 π k) :=
      hW.integrable_state hβ (m := 0) ENNReal.ofReal_ne_top hw.meas
        fun x => by rw [Real.eNorm_eq_ofReal_abs, abs_of_nonneg (hw.nonneg x)]
    rw [← ofReal_integral_eq_lintegral_ofReal is (Eventually.of_forall fun h => hw.nonneg _), ← ENNReal.ofReal_coe_nnreal,
      ← ENNReal.ofReal_pow hβ'.le, ← ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_le_ofReal_iff (hw.nonneg x0)] at h
    rwa [e]
  have iF : Integrable (fun q : X × A => F q.1 q.2) (E.visit x0 π k) :=
    (iw.const_mul c).mono' hF.aestronglyMeasurable (Eventually.of_forall fun q => hFw _ _)
  refine ⟨iF, ?_⟩
  have h1 : ∫ q, |F q.1 q.2| ∂(E.visit x0 π k) ≤ c * ∫ q, w q.1 ∂(E.visit x0 π k) :=
    (integral_mono iF.abs (iw.const_mul c) fun q => hFw _ _).trans_eq (integral_const_mul _ _)
  calc (γ : ℝ) ^ k * ∫ q, |F q.1 q.2| ∂(E.visit x0 π k)
      ≤ γ ^ k * (c * ∫ q, w q.1 ∂(E.visit x0 π k)) := by gcongr
    _ = ((γ / β : ℝ≥0) : ℝ) ^ k * (c * (β ^ k * ∫ q, w q.1 ∂(E.visit x0 π k))) := by
        rw [NNReal.coe_div, div_pow]; field_simp
    _ ≤ _ := by gcongr

lemma ratio_lt (hβ : 0 < β) (h : γ < β) : ((γ / β : ℝ≥0) : ℝ) < 1 := by
  rw [NNReal.coe_div, div_lt_one (by exact_mod_cast hβ)]; exact_mod_cast h

lemma Stationary.summable (hw : E.Stationary r β w) (hβ : 0 < β) (h : γ < β) {F : X → A → ℝ}
    (hF : Measurable fun q : X × A => F q.1 q.2) {c : ℝ} (hc : 0 ≤ c) (hFw : ∀ x a, |F x a| ≤ c * w x) :
    Summable fun k => (γ : ℝ) ^ k * ∫ q, F q.1 q.2 ∂(E.visit x0 π k) := by
  refine Summable.of_norm_bounded ((summable_geometric_of_lt_one (NNReal.coe_nonneg _) (ratio_lt hβ h)).mul_right (c * w x0))
    fun k => ?_
  rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (γ : ℝ) ^ k)]
  refine le_trans ?_ (hw.decay (x0 := x0) (π := π) (γ := γ) hβ hF hc hFw k).2
  gcongr
  exact abs_integral_le_integral_abs

/-- The reward of a step is the mean of the one-step reward along the visited states and actions. -/
lemma Stationary.rew_eq (hw : E.Stationary r β w) (hβ : 0 < β) (hr : Measurable r) (k : ℕ) :
    E.rew x0 π r k = ∫ q, E.backup r γ (fun _ => 0) q.1 q.2 ∂(E.visit x0 π k) := by
  have hi := hw.envelope.integrable_reward (x0 := x0) (π := π) (k := k) (m := 0) hβ hr ENNReal.ofReal_ne_top
  have hb : Measurable fun q : X × A => E.backup r γ (fun _ => 0) q.1 q.2 := measurable_backup hr measurable_const
  rw [rew, integral_law_succ k (f := fun τ => r (τ (Fin.last k)).2) (hr.comp (measurable_pi_apply _).snd)
    (by simpa using hi), visit, integral_map (E.measurable_sa x0 k).aemeasurable hb.aestronglyMeasurable]
  refine integral_congr_ae (Eventually.of_forall fun p => ?_)
  simp only [snoc_last, backup, mul_zero, add_zero]

lemma Stationary.rew_bound (hw : E.Stationary r β w) (x : X) (a : A) : |E.backup r γ (fun _ => 0) x a| ≤ 1 * w x := by
  simp only [backup, mul_zero, add_zero, one_mul]
  refine (abs_integral_le_integral_abs).trans (le_trans ?_ (hw.le x a))
  refine integral_mono_of_nonneg (Eventually.of_forall fun o => abs_nonneg _) (hw.integrable x a)
    (Eventually.of_forall fun o => ?_)
  exact le_add_of_nonneg_right (mul_nonneg (NNReal.coe_nonneg β) (hw.nonneg _))

lemma Stationary.summable_rew (hw : E.Stationary r β w) (hβ : 0 < β) (h : γ < β) (hr : Measurable r) :
    Summable fun k => (γ : ℝ) ^ k * E.rew x0 π r k := by
  simp only [hw.rew_eq (γ := γ) hβ hr]
  exact hw.summable hβ h (measurable_backup hr measurable_const) zero_le_one hw.rew_bound

/-- Finite-horizon returns converge to the discounted one. -/
lemma Stationary.tendsto_ret (hw : E.Stationary r β w) (hγ : 0 < γ) (h : γ < β) (hr : Measurable r) :
    Tendsto (fun N => E.ret x0 π r γ N) atTop (𝓝 (E.disc x0 π r γ)) := by
  have hβ := hγ.trans h
  have hW := hw.envelope.mono h.le
  have e : ∀ N, E.ret x0 π r γ N = ∑ k ∈ Finset.range N, (γ : ℝ) ^ k * E.rew x0 π r k := by
    intro N
    induction N with
    | zero => simp [ret]
    | succ N ih =>
      have hi := hw.envelope.integrable_reward (x0 := x0) (π := π) (k := N) (m := 0) hβ hr ENNReal.ofReal_ne_top
      rw [hW.ret_succ hγ hr (m := 0) ENNReal.ofReal_ne_top, ih, Finset.sum_range_succ, rew,
        integral_law_succ N (f := fun τ => r (τ (Fin.last N)).2) (hr.comp (measurable_pi_apply _).snd) (by simpa using hi)]
      simp
  simp only [e]
  exact (hw.summable_rew hβ h hr).hasSum.tendsto_sum_nat

/-- **Exact accounting without a horizon.** -/
theorem Stationary.value_eq (hw : E.Stationary r β w) (hγ : 0 < γ) (h : γ < β) (hr : Measurable r) {V : X → ℝ}
    (hV : Measurable V) (hVw : ∀ x, |V x| ≤ w x) (π : Policy A O) :
    V x0 = E.disc x0 π r γ + ∑' j, (γ : ℝ) ^ j * ∫ q, (V q.1 - E.backup r γ V q.1 q.2) ∂(E.visit x0 π j) := by
  have hβ := hγ.trans h
  have hW := hw.envelope.mono h.le
  have hVW : ∀ (_ : ℕ) x, ‖V x‖ₑ ≤ ENNReal.ofReal (w x) := fun _ x => by
    rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hVw x)
  have hB : ∀ x a, |E.backup r γ V x a| ≤ w x := fun x a => by
    have := hW.backup_le (n := 0) (hVW 0) x a
    rwa [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (hw.nonneg x)] at this
  have hs := hw.summable (x0 := x0) (π := π) hβ h (F := fun x a => V x - E.backup r γ V x a) (c := 2)
    ((hV.comp measurable_fst).sub (measurable_backup hr hV)) (by norm_num) fun x a => by
      have := abs_sub (V x) (E.backup r γ V x a); linarith [hVw x, hB x a]
  have h1 := hw.tendsto_ret (x0 := x0) (π := π) hγ h hr
  have h2 := hs.hasSum.tendsto_sum_nat
  have h3 : Tendsto (fun N => (γ : ℝ) ^ N * ∫ h, V (E.state x0 N h) ∂(E.law x0 π N)) atTop (𝓝 0) := by
    have hs3 := hw.summable (x0 := x0) (π := π) hβ h (F := fun x _ => V x) (c := 1)
      (hV.comp measurable_fst) zero_le_one fun x _ => by rw [one_mul]; exact hVw x
    exact hs3.tendsto_atTop_zero.congr fun N => by rw [integral_visit_fst hV]
  have h4 := (h1.add h2).add h3
  rw [add_zero] at h4
  refine tendsto_nhds_unique (tendsto_const_nhds.congr fun N => ?_) h4
  exact value_eq_ret_add (V := fun _ => V) hW hγ hr (fun _ => hV) hVW N 0 ENNReal.ofReal_ne_top

variable {Q : X → A → ℝ} {g : X → A}

lemma sup_eq (hg : ∀ x a, Q x a ≤ Q x (g x)) (x : X) : (⨆ a, Q x a) = Q x (g x) :=
  haveI : Nonempty A := ⟨g x⟩
  le_antisymm (ciSup_le (hg x)) (le_ciSup (f := fun a => Q x a) ⟨_, by rintro _ ⟨a, rfl⟩; exact hg x a⟩ _)

/-- Any policy earns at most what `Q` claims less the errors it meets; the stationary greedy policy earns exactly that. -/
theorem Stationary.claims (hw : E.Stationary r β w) (hγ : 0 < γ) (h : γ < β) (hr : Measurable r)
    (hQ : Measurable fun q : X × A => Q q.1 q.2) (hQw : ∀ x a, |Q x a| ≤ w x) (hgm : Measurable g)
    (hg : ∀ x a, Q x a ≤ Q x (g x)) :
    (∀ π, E.disc x0 π r γ ≤ (⨆ a, Q x0 a) - ∑' j, (γ : ℝ) ^ j * ∫ q, E.errS r γ Q q.1 q.2 ∂(E.visit x0 π j)) ∧
    E.disc x0 (E.playS x0 g hgm) r γ
      = (⨆ a, Q x0 a) - ∑' j, (γ : ℝ) ^ j * ∫ q, E.errS r γ Q q.1 q.2 ∂(E.visit x0 (E.playS x0 g hgm) j) := by
  have hβ := hγ.trans h
  have hW := hw.envelope.mono h.le
  set V : X → ℝ := fun x => ⨆ a, Q x a with hVdef
  have hVe : ∀ x, V x = Q x (g x) := sup_eq hg
  have hV : Measurable V := by rw [funext hVe]; exact hQ.comp (measurable_id.prodMk hgm)
  have hVw : ∀ x, |V x| ≤ w x := fun x => by rw [hVe]; exact hQw _ _
  have hB : ∀ x a, |E.backup r γ V x a| ≤ w x := fun x a => by
    have := hW.backup_le (n := 0) (V := V)
      (fun x => by rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hVw x)) x a
    rwa [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (hw.nonneg x)] at this
  have mB : Measurable fun q : X × A => E.backup r γ V q.1 q.2 := measurable_backup hr hV
  have mE : Measurable fun q : X × A => E.errS r γ Q q.1 q.2 := hQ.sub mB
  have mD : Measurable fun q : X × A => V q.1 - E.backup r γ V q.1 q.2 := (hV.comp measurable_fst).sub mB
  have bE : ∀ x a, |E.errS r γ Q x a| ≤ 2 * w x := fun x a => by
    have := abs_sub (Q x a) (E.backup r γ V x a)
    change |Q x a - E.backup r γ V x a| ≤ _
    linarith [hQw x a, hB x a]
  have bD : ∀ x a, |V x - E.backup r γ V x a| ≤ 2 * w x := fun x a => by
    have := abs_sub (V x) (E.backup r γ V x a); linarith [hVw x, hB x a]
  constructor
  · intro π
    have e := hw.value_eq (x0 := x0) hγ h hr hV hVw π
    have sE := hw.summable (x0 := x0) (π := π) hβ h (F := E.errS r γ Q) mE zero_le_two bE
    have sD := hw.summable (x0 := x0) (π := π) hβ h (F := fun x a => V x - E.backup r γ V x a) mD zero_le_two bD
    have key : ∀ j, (γ : ℝ) ^ j * ∫ q, E.errS r γ Q q.1 q.2 ∂(E.visit x0 π j)
        ≤ (γ : ℝ) ^ j * ∫ q, (V q.1 - E.backup r γ V q.1 q.2) ∂(E.visit x0 π j) := by
      intro j
      have iE := (hw.decay (x0 := x0) (π := π) (γ := γ) hβ (F := E.errS r γ Q) mE zero_le_two bE j).1
      have iD := (hw.decay (x0 := x0) (π := π) (γ := γ) hβ (F := fun x a => V x - E.backup r γ V x a) mD zero_le_two bD j).1
      refine mul_le_mul_of_nonneg_left (integral_mono iE iD fun q => ?_) (by positivity)
      exact sub_le_sub_right ((hg q.1 q.2).trans_eq (hVe q.1).symm) _
    have := sE.tsum_le_tsum key sD
    change _ ≤ V x0 - _
    linarith
  · have e := hw.value_eq (x0 := x0) hγ h hr hV hVw (E.playS x0 g hgm)
    change _ = V x0 - _
    rw [eq_sub_iff_add_eq, e]
    congr 1
    refine tsum_congr fun j => ?_
    have e1 := integral_visit_det (E := E) (x0 := x0) (π := E.playS x0 g hgm) (k := j) hgm rfl (F := E.errS r γ Q) mE
    have e2 := integral_visit_det (E := E) (x0 := x0) (π := E.playS x0 g hgm) (k := j) hgm rfl
      (F := fun x a => V x - E.backup r γ V x a) mD
    rw [e1, e2]
    congr 2 with x
    exact congrArg (· - _) (hVe _).symm

/-! ### The fixed point -/

/-- One backup shrinks weighted distances by `γ / β`. -/
lemma Stationary.contract (hw : E.Stationary r β w) (hβ : 0 < β) (hr : Measurable r) {V V' : X → ℝ} (hV : Measurable V)
    (hV' : Measurable V') {c c1 : ℝ} (hb : ∀ x, |V x| ≤ c1 * w x) (hb' : ∀ x, |V' x| ≤ c1 * w x) (hc : 0 ≤ c)
    (hd : ∀ x, |V x - V' x| ≤ c * w x) (x : X) (a : A) :
    |E.backup r γ V x a - E.backup r γ V' x a| ≤ (γ / β : ℝ≥0) * c * w x := by
  have hβ' : (0 : ℝ) < β := hβ
  have hst := step_meas' (E := E) x a
  have hR : Integrable r (E.obs (x, a)) := (hw.integrable x a).mono' hr.aestronglyMeasurable
    (Eventually.of_forall fun o => le_add_of_nonneg_right (mul_nonneg hβ'.le (hw.nonneg _)))
  have hw1 : Integrable (fun o => β * w (E.step x a o)) (E.obs (x, a)) := by
    refine (hw.integrable x a).mono' ((hw.meas.comp hst).const_mul _).aestronglyMeasurable (Eventually.of_forall fun o => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg hβ'.le (hw.nonneg _))]
    exact le_add_of_nonneg_left (abs_nonneg _)
  have hw2 : Integrable (fun o => w (E.step x a o)) (E.obs (x, a)) := by
    have := hw1.const_mul (β : ℝ)⁻¹
    simpa [← mul_assoc, inv_mul_cancel₀ hβ'.ne'] using this
  have hw3 : ∫ o, w (E.step x a o) ∂(E.obs (x, a)) ≤ (β : ℝ)⁻¹ * w x := by
    rw [le_inv_mul_iff₀ hβ', ← integral_const_mul]
    exact (integral_mono hw1 (hw.integrable x a) fun o => le_add_of_nonneg_left (abs_nonneg _)).trans (hw.le x a)
  have iV : ∀ {U : X → ℝ}, Measurable U → (∀ x, |U x| ≤ c1 * w x) →
      Integrable (fun o => r o + γ * U (E.step x a o)) (E.obs (x, a)) := fun hU hUb =>
    hR.add (((hw2.const_mul c1).mono' (hU.comp hst).aestronglyMeasurable (Eventually.of_forall fun o => hUb _)).const_mul _)
  rw [backup, backup, ← integral_sub (iV hV hb) (iV hV' hb')]
  calc |∫ o, (r o + γ * V (E.step x a o) - (r o + γ * V' (E.step x a o))) ∂(E.obs (x, a))|
      ≤ ∫ o, |r o + γ * V (E.step x a o) - (r o + γ * V' (E.step x a o))| ∂(E.obs (x, a)) := abs_integral_le_integral_abs
    _ ≤ ∫ o, γ * c * w (E.step x a o) ∂(E.obs (x, a)) := by
        refine integral_mono_of_nonneg (Eventually.of_forall fun _ => abs_nonneg _) (hw2.const_mul _)
          (Eventually.of_forall fun o => ?_)
        have : r o + γ * V (E.step x a o) - (r o + γ * V' (E.step x a o)) = γ * (V (E.step x a o) - V' (E.step x a o)) := by ring
        simp only [this, abs_mul, NNReal.abs_eq, mul_assoc]
        exact mul_le_mul_of_nonneg_left (hd _) (NNReal.coe_nonneg γ)
    _ ≤ γ * c * ((β : ℝ)⁻¹ * w x) := by
        rw [integral_const_mul]; exact mul_le_mul_of_nonneg_left hw3 (mul_nonneg (NNReal.coe_nonneg γ) hc)
    _ = _ := by rw [NNReal.coe_div]; ring

lemma abs_iSup_sub_le [Finite A] [Nonempty A] {f f' : A → ℝ} {c : ℝ} (h : ∀ a, |f a - f' a| ≤ c) :
    |(⨆ a, f a) - ⨆ a, f' a| ≤ c := by
  have b := Set.finite_range f |>.bddAbove
  have b' := Set.finite_range f' |>.bddAbove
  rw [abs_sub_le_iff]
  constructor
  · rw [sub_le_iff_le_add]
    exact ciSup_le fun a => by linarith [(abs_le.1 (h a)).2, le_ciSup b' a]
  · rw [sub_le_iff_le_add]
    exact ciSup_le fun a => by linarith [(abs_le.1 (h a)).1, le_ciSup b a]

/-- With finitely many actions the discounted Bellman equation has a measurable solution under the growth bound, and it is
the limit of the finite-horizon optimal values. -/
theorem Stationary.exists_fixed [Finite A] [Nonempty A] [MeasurableSingletonClass A] (hw : E.Stationary r β w) (hγ : 0 < γ)
    (h : γ < β) (hr : Measurable r) :
    ∃ V : X → ℝ, Measurable V ∧ (∀ x, |V x| ≤ w x) ∧ (∀ x, V x = ⨆ a, E.backup r γ V x a) ∧
      ∀ x, Tendsto (fun n => E.Vstar r γ n x) atTop (𝓝 (V x)) := by
  have hβ := hγ.trans h
  have hW := hw.envelope.mono h.le
  set δ : ℝ := ((γ / β : ℝ≥0) : ℝ) with hδ
  have hδ0 : 0 ≤ δ := NNReal.coe_nonneg _
  have hδ1 : δ < 1 := ratio_lt hβ h
  have hVm : ∀ n, Measurable (E.Vstar r γ n) := by
    intro n
    induction n with
    | zero => exact measurable_const
    | succ n ih =>
      have hb : Measurable fun q : X × A => E.backup r γ (E.Vstar r γ n) q.1 q.2 := measurable_backup hr ih
      exact Measurable.iSup fun a => hb.comp (f := fun x => (x, a)) (measurable_id.prodMk measurable_const)
  obtain ⟨g, hg⟩ : ∃ g, IsGreedy (E.Qstar r γ) g := exists_greedy fun n a => by
    cases n with
    | zero => exact measurable_const
    | succ n =>
      have hb : Measurable fun q : X × A => E.backup r γ (E.Vstar r γ n) q.1 q.2 := measurable_backup hr (hVm n)
      exact hb.comp (f := fun x => (x, a)) (measurable_id.prodMk measurable_const)
  have hVb : ∀ n x, |E.Vstar r γ n x| ≤ w x := fun n x => by
    have := Vstar_le_envelope hW hg n x
    rwa [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (hw.nonneg x)] at this
  have hstep : ∀ n x, |E.Vstar r γ n x - E.Vstar r γ (n + 1) x| ≤ δ ^ n * w x := by
    intro n
    induction n with
    | zero => intro x; simpa [Vstar] using hVb 1 x
    | succ n ih =>
      intro x
      refine abs_iSup_sub_le fun a => ?_
      have := hw.contract (γ := γ) (c1 := 1) hβ hr (hVm n) (hVm (n + 1)) (by simpa using hVb n) (by simpa using hVb (n + 1))
        (pow_nonneg hδ0 n) ih x a
      rwa [← hδ, ← pow_succ'] at this
  have hd : ∀ x n, dist (E.Vstar r γ n x) (E.Vstar r γ (n + 1) x) ≤ w x * δ ^ n := fun x n => by
    rw [Real.dist_eq, mul_comm]; exact hstep n x
  choose V hlim using fun x => cauchySeq_tendsto_of_complete (cauchySeq_of_le_geometric δ (w x) hδ1 (hd x))
  have hVmeas : Measurable V := measurable_of_tendsto_metrizable hVm (tendsto_pi_nhds.2 hlim)
  have hVw : ∀ x, |V x| ≤ w x := fun x => le_of_tendsto (hlim x).abs (Eventually.of_forall fun n => hVb n x)
  have hrate : ∀ n x, |E.Vstar r γ n x - V x| ≤ δ ^ n / (1 - δ) * w x := fun n x => by
    have := dist_le_of_le_geometric_of_tendsto δ (w x) hδ1 (hd x) (hlim x) n
    rw [Real.dist_eq] at this
    refine this.trans_eq (by ring)
  refine ⟨V, hVmeas, hVw, fun x => ?_, hlim⟩
  have h0 : Tendsto (fun n => δ * (δ ^ n / (1 - δ)) * w x) atTop (𝓝 0) := by
    have := (((tendsto_pow_atTop_nhds_zero_of_lt_one hδ0 hδ1).div_const (1 - δ)).const_mul δ).mul_const (w x)
    simpa using this
  have h1 : Tendsto (fun n => E.Vstar r γ (n + 1) x) atTop (𝓝 (⨆ a, E.backup r γ V x a)) := by
    refine tendsto_iff_dist_tendsto_zero.2 (squeeze_zero (fun _ => dist_nonneg) (fun n => ?_) h0)
    rw [Real.dist_eq]
    refine abs_iSup_sub_le fun a => ?_
    exact hw.contract (γ := γ) (c1 := 1) hβ hr (hVm n) hVmeas (by simpa using hVb n) (by simpa using hVw)
      (div_nonneg (pow_nonneg hδ0 n) (by linarith)) (hrate n) x a
  exact tendsto_nhds_unique ((tendsto_add_atTop_iff_nat 1).2 (hlim x)) h1

end Env

lemma Env.Stationary.abs {E : Env X A O} {r : O → ℝ} {β : ℝ≥0} {w : X → ℝ} (hw : E.Stationary r β w) :
    E.Stationary (fun o => |r o|) β w :=
  ⟨hw.meas, hw.nonneg, by simpa only [abs_abs] using hw.integrable, by simpa only [abs_abs] using hw.le⟩

/-- Averaging over worlds commutes with the discounted sum. -/
lemma tsum_mix {H : ℕ → Type*} [∀ k, MeasurableSpace (H k)] {κ : ∀ k, Kernel Θ (H k)} [∀ k, IsMarkovKernel (κ k)]
    {ρ : Measure Θ} [SFinite ρ] {f : ∀ k, H k → ℝ} {γ : ℝ≥0} (hi : ∀ k, Integrable (f k) (κ k ∘ₘ ρ))
    (hsum : Summable fun k => (γ : ℝ) ^ k * ∫ h, |f k h| ∂(κ k ∘ₘ ρ)) :
    ∑' k, (γ : ℝ) ^ k * ∫ h, f k h ∂(κ k ∘ₘ ρ) = ∫ θ, ∑' k, (γ : ℝ) ^ k * ∫ h, f k h ∂(κ k θ) ∂ρ := by
  have i1 : ∀ k, Integrable (fun θ => ∫ h, f k h ∂(κ k θ)) ρ := fun k => integrable_mix (hi k)
  have e2 : ∀ k, ∫ θ, |∫ h, f k h ∂(κ k θ)| ∂ρ ≤ ∫ h, |f k h| ∂(κ k ∘ₘ ρ) := fun k => by
    rw [integral_mix (hi k).abs]
    exact integral_mono (i1 k).abs (integrable_mix (hi k).abs) fun θ => abs_integral_le_integral_abs
  have hs : Summable fun k => ∫ θ, ‖(γ : ℝ) ^ k * ∫ h, f k h ∂(κ k θ)‖ ∂ρ := by
    refine Summable.of_nonneg_of_le (fun k => integral_nonneg fun _ => norm_nonneg _) (fun k => ?_) hsum
    simp only [norm_mul, norm_pow, Real.norm_eq_abs, NNReal.abs_eq]
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left (e2 k) (by positivity)
  have hF := (hasSum_integral_of_summable_integral_norm (fun k => (i1 k).const_mul ((γ : ℝ) ^ k)) hs).tsum_eq
  rw [← hF]
  exact tsum_congr fun k => by rw [integral_const_mul, integral_mix (hi k)]

namespace DensityModel

variable {ν : Measure Θ} {μ : Measure O} [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A)

/-- Bayes expected discounted return over an endless life, averaged over true worlds drawn from the prior. -/
noncomputable def bayesDisc (r : O → ℝ) (γ : ℝ≥0) (z0 : Z) (π : Policy A O) : ℝ :=
  ∫ θ, D.belief z0 θ * (D.world θ).disc (D.phys z0) π r γ ∂ν

/-- Stationary growth bound with slack `β`: `w` dominates the mean absolute reward now plus `β` times itself later. -/
structure GrowthS (r : O → ℝ) (β : ℝ≥0) (w : Z → ℝ) : Prop where
  meas : Measurable w
  nonneg : ∀ z, 0 ≤ w z
  integrable : ∀ z a, Integrable (fun o => (|r o| + β * w (D.upd z a o)) * D.pred z a o) μ
  le : ∀ z a, ∫ o, (|r o| + β * w (D.upd z a o)) * D.pred z a o ∂μ ≤ w z

/-- Play the rule `g` that reads only the memory. -/
noncomputable def playS (z0 : Z) (g : Z → A) (hg : Measurable g) : Policy A O :=
  Policy.det (fun k h => g (D.memAfter z0 k h)) fun k => hg.comp (D.memory.measurable_state z0 k)

/-- Bellman error of a stationary table. -/
noncomputable def errS (r : O → ℝ) (γ : ℝ≥0) (Q : Z → A → ℝ) (z : Z) (a : A) : ℝ :=
  Q z a - D.look r γ (fun z => ⨆ a, Q z a) z a

variable {D} {r : O → ℝ} {β γ : ℝ≥0} {w : Z → ℝ} {z0 : Z}

lemma GrowthS.stationary (hw : D.GrowthS r β w) : D.memory.Stationary r β w where
  meas := hw.meas
  nonneg := hw.nonneg
  integrable z a := by
    change Integrable _ (densKer μ D.predU (z, a))
    rw [densKer_apply D.predU_meas, integrable_withDensity_iff_integrable_smul' (measurable_section D.predU_meas (z, a)).ennreal_ofReal
      (Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine (hw.integrable z a).congr (Eventually.of_forall fun o => ?_)
    change _ = (ENNReal.ofReal (D.pred z a o)).toReal • _
    rw [ENNReal.toReal_ofReal (D.pred_nonneg _ _ _), smul_eq_mul, mul_comm]
    rfl
  le z a := (integral_densKer D.predU_meas (fun _ _ => D.pred_nonneg _ _ _) (z, a) _).trans_le (hw.le z a)

/-- Theorem 1 without a horizon. -/
theorem bayesDisc_eq (hβ : 0 < β) (h : γ < β) (hr : Measurable r) (hw : D.GrowthS r β w) (z0 : Z) (π : Policy A O) :
    D.bayesDisc r γ z0 π = D.memory.disc z0 π r γ := by
  have hs := hw.stationary
  let κ : ∀ k, Kernel Θ (Hist A O (k + 1)) := fun k => ⟨_, D.toModel.measurable_law z0 π (k + 1)⟩
  have mk : ∀ k, IsMarkovKernel (κ k) := fun k => ⟨fun θ => (D.world θ).isProb_law (D.phys z0) π (k + 1)⟩
  have hb : ∀ k, κ k ∘ₘ D.toModel.post z0 = D.memory.law z0 π (k + 1) := fun k => D.toModel.bind_law z0 π (k + 1)
  have hi : ∀ k, Integrable (fun τ : Hist A O (k + 1) => r (τ (Fin.last k)).2) (κ k ∘ₘ D.toModel.post z0) := fun k => by
    rw [hb]; exact hs.envelope.integrable_last (m := 0) hβ hr ENNReal.ofReal_ne_top
  have hsum := hs.abs.summable_rew (x0 := z0) (π := π) hβ h (measurable_norm.comp hr)
  have key := tsum_mix (γ := γ) (κ := κ) (ρ := D.toModel.post z0) hi (by simp only [hb]; exact hsum)
  simp only [hb] at key
  rw [integral_belief] at key
  exact key.symm

lemma errS_eq (Q : Z → A → ℝ) : D.memory.errS r γ Q = D.errS r γ Q := by
  funext z a; rw [Env.errS, look_eq, errS]

/-- **Theorem 3 without a horizon.** `Q` and its greedy rule `g` read only the memory. Against every history-dependent policy,
the loss is at most the discounted Bellman errors met by `g`, minus those met by the competitor, averaged over true worlds. -/
theorem discounted_greedy_loss (hγ : 0 < γ) (h : γ < β) (hr : Measurable r) (hw : D.GrowthS r β w) (z0 : Z)
    {Q : Z → A → ℝ} {g : Z → A} (hQ : Measurable fun q : Z × A => Q q.1 q.2) (hQw : ∀ z a, |Q z a| ≤ w z)
    (hgm : Measurable g) (hg : ∀ z a, Q z a ≤ Q z (g z)) (π : Policy A O) :
    D.bayesDisc r γ z0 π - D.bayesDisc r γ z0 (D.playS z0 g hgm) ≤
      ∑' j, (γ : ℝ) ^ j * (D.bayesMean z0 (D.playS z0 g hgm) j (D.errS r γ Q) - D.bayesMean z0 π j (D.errS r γ Q)) := by
  have hβ := hγ.trans h
  have hs := hw.stationary
  obtain ⟨c1, c2⟩ := hs.claims (x0 := z0) hγ h hr hQ hQw hgm hg
  have hW := hs.envelope.mono h.le
  have hVe := Env.sup_eq (Q := Q) hg
  have hV : Measurable fun z => ⨆ a, Q z a := by rw [funext hVe]; exact hQ.comp (measurable_id.prodMk hgm)
  have mE : Measurable fun q : Z × A => D.memory.errS r γ Q q.1 q.2 := hQ.sub (Env.measurable_backup hr hV)
  have bE : ∀ z a, |D.memory.errS r γ Q z a| ≤ 2 * w z := fun z a => by
    have hB := hW.backup_le (n := 0) (V := fun z => ⨆ a, Q z a)
      (fun z => by rw [Real.eNorm_eq_ofReal_abs, hVe]; exact ENNReal.ofReal_le_ofReal (hQw _ _)) z a
    rw [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (hw.nonneg z)] at hB
    have := abs_sub (Q z a) (D.memory.backup r γ (fun z => ⨆ a, Q z a) z a)
    change |Q z a - D.memory.backup r γ (fun z => ⨆ a, Q z a) z a| ≤ _
    linarith [hQw z a]
  have hmean : ∀ (π : Policy A O) j, D.bayesMean z0 π j (D.errS r γ Q)
      = ∫ q, D.memory.errS r γ Q q.1 q.2 ∂(D.memory.visit z0 π j) := fun π j => by
    rw [← errS_eq]
    exact bayesMean_eq mE (hs.decay (γ := γ) hβ (F := D.memory.errS r γ Q) mE zero_le_two bE j).1
  have hsum : ∀ π : Policy A O, Summable fun j => (γ : ℝ) ^ j * ∫ q, D.memory.errS r γ Q q.1 q.2 ∂(D.memory.visit z0 π j) :=
    fun π => hs.summable hβ h (F := D.memory.errS r γ Q) mE zero_le_two bE
  simp only [hmean, mul_sub]
  rw [(hsum _).tsum_sub (hsum _), bayesDisc_eq hβ h hr hw, bayesDisc_eq hβ h hr hw]
  have c1' := c1 π
  have c2' : D.memory.disc z0 (D.playS z0 g hgm) r γ = _ := c2
  have c3 : ∑' j, (γ : ℝ) ^ j * ∫ q, D.memory.errS r γ Q q.1 q.2 ∂(D.memory.visit z0 (D.playS z0 g hgm) j)
      = ∑' j, (γ : ℝ) ^ j * ∫ q, D.memory.errS r γ Q q.1 q.2 ∂(D.memory.visit z0 (D.memory.playS z0 g hgm) j) := rfl
  linarith

/-- **Theorem 2 without a horizon.** The Bellman equation on memory has a solution `Vs`. From every initial memory it is the
maximum of the Bayes expected discounted return over all history-dependent policies, one stationary rule on the memory attains
it everywhere, and the finite-horizon values converge to it. -/
theorem discounted_optimal [Finite A] [Nonempty A] [MeasurableSingletonClass A] (hγ : 0 < γ) (h : γ < β) (hr : Measurable r)
    (hw : D.GrowthS r β w) :
    ∃ Vs : Z → ℝ, Measurable Vs ∧ (∀ z, Vs z = ⨆ a, D.look r γ Vs z a) ∧
      (∀ z0, IsGreatest (Set.range (D.bayesDisc r γ z0)) (Vs z0)) ∧
      (∃ g : Z → A, ∃ hg : Measurable g, ∀ z0, D.bayesDisc r γ z0 (D.playS z0 g hg) = Vs z0) ∧
      ∀ z, Tendsto (fun n => D.V r γ n z) atTop (𝓝 (Vs z)) := by
  have hβ := hγ.trans h
  have hs := hw.stationary
  obtain ⟨V, hV, hVw, hfix, hlim⟩ := hs.exists_fixed hγ h hr
  have hQ : Measurable fun q : Z × A => D.memory.backup r γ V q.1 q.2 := Env.measurable_backup hr hV
  have hW := hs.envelope.mono h.le
  have hQw : ∀ z a, |D.memory.backup r γ V z a| ≤ w z := fun z a => by
    have := hW.backup_le (n := 0) (V := V)
      (fun z => by rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hVw z)) z a
    rwa [Real.eNorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (hw.nonneg z)] at this
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun _ : ℕ => D.memory.backup r γ V) fun _ a =>
    hQ.comp (f := fun z => (z, a)) (measurable_id.prodMk measurable_const)
  have herr : ∀ z a, D.memory.errS r γ (D.memory.backup r γ V) z a = 0 := fun z a => by
    rw [Env.errS, ← funext hfix, sub_self]
  have hmain : ∀ z0, (∀ π, D.bayesDisc r γ z0 π ≤ V z0) ∧ D.bayesDisc r γ z0 (D.playS z0 (g 0) (hg.meas 0)) = V z0 := by
    intro z0
    obtain ⟨c1, c2⟩ := hs.claims (x0 := z0) hγ h hr hQ hQw (hg.meas 0) (hg.le 0)
    simp only [herr, integral_zero, mul_zero, tsum_zero, sub_zero, ← hfix z0] at c1 c2
    exact ⟨fun π => by rw [bayesDisc_eq hβ h hr hw]; exact c1 π, by rw [bayesDisc_eq hβ h hr hw]; exact c2⟩
  refine ⟨V, hV, fun z => ?_, fun z0 => ⟨⟨_, (hmain z0).2⟩, by rintro _ ⟨π, rfl⟩; exact (hmain z0).1 π⟩,
    ⟨g 0, hg.meas 0, fun z0 => (hmain z0).2⟩, fun z => ?_⟩
  · rw [hfix z]; simp only [look_eq]
  · simpa only [V_eq] using hlim z

end DensityModel

end Bamdp
