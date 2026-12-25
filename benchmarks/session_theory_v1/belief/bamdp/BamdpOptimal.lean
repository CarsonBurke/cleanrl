import BamdpControl

/-!
# Optimal values, optimal policies, and the price of an imperfect `Q`

`n` always counts the steps left, the current one included. The policy class is every measurable randomized
history-dependent policy.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {X A O : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O]

/-- The value a table `Q` claims: its best action, and nothing when no step is left. -/
noncomputable def claimed (Q : ℕ → X → A → ℝ) : ℕ → X → ℝ
  | 0, _ => 0
  | n + 1, x => ⨆ a, Q (n + 1) x a

/-- `g` measurably picks a maximizer of `Q`. For finite `A` one always exists: `exists_greedy`. -/
structure IsGreedy (Q : ℕ → X → A → ℝ) (g : ℕ → X → A) : Prop where
  meas : ∀ n, Measurable (g n)
  le : ∀ n x a, Q n x a ≤ Q n x (g n x)

lemma IsGreedy.claimed_eq {Q : ℕ → X → A → ℝ} {g : ℕ → X → A} (hg : IsGreedy Q g) (n : ℕ) (x : X) :
    claimed Q (n + 1) x = Q (n + 1) x (g (n + 1) x) :=
  haveI : Nonempty A := ⟨g 0 x⟩
  le_antisymm (ciSup_le (hg.le _ _)) (le_ciSup (f := fun a => Q (n + 1) x a) ⟨_, by rintro _ ⟨a, rfl⟩; exact hg.le _ _ a⟩ _)

/-- Finite action sets have measurable greedy selectors. -/
theorem exists_greedy [Finite A] [Nonempty A] [MeasurableSingletonClass A] {Q : ℕ → X → A → ℝ}
    (hQ : ∀ n a, Measurable fun x => Q n x a) : ∃ g, IsGreedy Q g := by
  classical
  have := Fintype.ofFinite A
  have key : ∀ n, ∃ g : X → A, Measurable g ∧ ∀ x a, Q n x a ≤ Q n x (g x) := by
    intro n
    have : ∀ s : Finset A, ∃ g : X → A, Measurable g ∧ ∀ x, ∀ a ∈ s, Q n x a ≤ Q n x (g x) := by
      intro s
      induction s using Finset.induction_on with
      | empty => exact ⟨fun _ => Classical.arbitrary A, measurable_const, by simp⟩
      | insert b s _ ih =>
        obtain ⟨g, hg, h⟩ := ih
        have hQg : Measurable fun x => Q n x (g x) := by
          have : Measurable fun q : X × A => Q n q.1 q.2 := measurable_from_prod_countable_left (hQ n)
          exact this.comp (measurable_id.prodMk hg)
        refine ⟨fun x => if Q n x (g x) ≤ Q n x b then b else g x,
          Measurable.ite (measurableSet_le hQg (hQ n b)) measurable_const hg, fun x a ha => ?_⟩
        rcases Finset.mem_insert.1 ha with rfl | ha
        · dsimp only; split_ifs with c
          · exact le_rfl
          · exact (not_le.1 c).le
        · dsimp only; split_ifs with c
          · exact (h x a ha).trans c
          · exact h x a ha
    obtain ⟨g, hg, h⟩ := this Finset.univ
    exact ⟨g, hg, fun x a => h x a (Finset.mem_univ a)⟩
  choose g hg h using key
  exact ⟨g, hg, h⟩

namespace Env

variable (E : Env X A O) (r : O → ℝ) (γ : ℝ≥0)

/-- Optimal value with `n` steps left, by the Bellman recursion. -/
noncomputable def Vstar : ℕ → X → ℝ
  | 0, _ => 0
  | n + 1, x => ⨆ a, E.backup r γ (Vstar n) x a

/-- Optimal action value with `n` steps left. -/
noncomputable def Qstar : ℕ → X → A → ℝ
  | 0, _, _ => 0
  | n + 1, x, a => E.backup r γ (E.Vstar r γ n) x a

lemma claimed_Qstar : ∀ n, claimed (E.Qstar r γ) n = E.Vstar r γ n
  | 0 => rfl
  | _ + 1 => rfl

/-- One-step inconsistency of `Q`, with `n` steps left after this one. -/
noncomputable def bellmanErr (Q : ℕ → X → A → ℝ) (n : ℕ) (x : X) (a : A) : ℝ :=
  Q (n + 1) x a - E.backup r γ (claimed Q n) x a

/-- Play `g` for a horizon of `N`: at step `k` read only the current state and that `N - k` steps are left. -/
noncomputable def play (x0 : X) (N : ℕ) (g : ℕ → X → A) (hg : ∀ n, Measurable (g n)) : Policy A O :=
  Policy.det (fun k h => g (N - k) (E.state x0 k h)) fun k => (hg _).comp (E.measurable_state x0 k)

variable {E r γ} {x0 : X} {W : ℕ → X → ℝ≥0∞} {N : ℕ}

lemma measurable_claimed {Q : ℕ → X → A → ℝ} {g : ℕ → X → A} (hg : IsGreedy Q g)
    (hQ : ∀ n, Measurable fun q : X × A => Q n q.1 q.2) : ∀ n, Measurable (claimed Q n)
  | 0 => measurable_const
  | n + 1 => by
    rw [funext (hg.claimed_eq n)]
    exact (hQ _).comp (measurable_id.prodMk (hg.meas _))

lemma claimed_le_envelope {Q : ℕ → X → A → ℝ} {g : ℕ → X → A} (hg : IsGreedy Q g)
    (hQW : ∀ n x a, ‖Q n x a‖ₑ ≤ W n x) : ∀ n x, ‖claimed Q n x‖ₑ ≤ W n x
  | 0, x => by simp [claimed]
  | n + 1, x => by rw [hg.claimed_eq]; exact hQW _ _ _

lemma measurable_bellmanErr (hr : Measurable r) {Q : ℕ → X → A → ℝ} {g : ℕ → X → A} (hg : IsGreedy Q g)
    (hQ : ∀ n, Measurable fun q : X × A => Q n q.1 q.2) (n : ℕ) :
    Measurable fun q : X × A => E.bellmanErr r γ Q n q.1 q.2 :=
  (hQ _).sub (measurable_backup hr (measurable_claimed hg hQ n))

lemma Envelope.integrable_visit (hW : E.Envelope r γ W) (hγ : 0 < γ) {π : Policy A O} {k m : ℕ} (hfin : W (m + k) x0 ≠ ∞)
    {F : X → A → ℝ} (hF : Measurable fun q : X × A => F q.1 q.2) (hFW : ∀ x a, ‖F x a‖ₑ ≤ W m x) :
    Integrable (fun q => F q.1 q.2) (E.visit x0 π k) := by
  rw [visit, integrable_map_measure hF.aestronglyMeasurable (E.measurable_sa x0 k).aemeasurable]
  exact hW.integrable_dec hγ hfin hF hFW

/-- At a step where the policy plays `g`, the visited actions are those of `g`. -/
lemma integral_visit_det {π : Policy A O} {k : ℕ} {f : X → A} (hf : Measurable f)
    (hπ : π.act k = Kernel.deterministic (fun h => f (E.state x0 k h)) (hf.comp (E.measurable_state x0 k)))
    {F : X → A → ℝ} (hF : Measurable fun q : X × A => F q.1 q.2) :
    ∫ q, F q.1 q.2 ∂(E.visit x0 π k) = ∫ h, F (E.state x0 k h) (f (E.state x0 k h)) ∂(E.law x0 π k) := by
  have hm : Measurable fun h : Hist A O k => (h, f (E.state x0 k h)) :=
    measurable_id.prodMk (hf.comp (E.measurable_state x0 k))
  rw [visit, integral_map (E.measurable_sa x0 k).aemeasurable hF.aestronglyMeasurable, dec, hπ,
    Measure.compProd_deterministic]
  exact integral_map hm.aemeasurable (hF.comp (E.measurable_sa x0 k)).aestronglyMeasurable

/-- `value_eq_ret_add` over a whole horizon, for a value that promises nothing at the end. -/
lemma value_sub_ret (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞) {V : ℕ → X → ℝ}
    (hV : ∀ n, Measurable (V n)) (hVW : ∀ n x, ‖V n x‖ₑ ≤ W n x) (h0 : ∀ x, V 0 x = 0) (π : Policy A O) :
    V N x0 = E.ret x0 π r γ N + ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ q, (V (N - 1 - j + 1) q.1 - E.backup r γ (V (N - 1 - j)) q.1 q.2) ∂(E.visit x0 π j) := by
  have := value_eq_ret_add (π := π) hW hγ hr hV hVW N 0 (by rwa [zero_add])
  simpa [h0] using this

section Loss

variable {Q : ℕ → X → A → ℝ} {g : ℕ → X → A}

/-- No policy earns more than `Q` claims, less the errors of `Q` along that policy's own path. -/
theorem ret_le_claimed_sub (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hQ : ∀ n, Measurable fun q : X × A => Q n q.1 q.2) (hQW : ∀ n x a, ‖Q n x a‖ₑ ≤ W n x) (hg : IsGreedy Q g)
    (π : Policy A O) :
    E.ret x0 π r γ N ≤ claimed Q N x0
      - ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * ∫ q, E.bellmanErr r γ Q (N - 1 - j) q.1 q.2 ∂(E.visit x0 π j) := by
  have mc := measurable_claimed hg hQ
  have hc := claimed_le_envelope hg hQW
  have h := value_sub_ret hW hγ hr hfin mc hc (fun _ => rfl) π
  have key : ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * ∫ q, E.bellmanErr r γ Q (N - 1 - j) q.1 q.2 ∂(E.visit x0 π j)
      ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
        ∫ q, (claimed Q (N - 1 - j + 1) q.1 - E.backup r γ (claimed Q (N - 1 - j)) q.1 q.2) ∂(E.visit x0 π j) := by
    refine Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left ?_ (by positivity)
    have hj' := Finset.mem_range.1 hj
    have hf : W (N - 1 - j + 1 + j) x0 ≠ ∞ := by rwa [show N - 1 - j + 1 + j = N by omega]
    have iB := hW.integrable_visit (π := π) hγ hf (measurable_backup hr (mc (N - 1 - j)))
      fun x a => hW.backup_le (hc _) x a
    refine integral_mono ((hW.integrable_visit hγ hf (hQ _) (hQW _)).sub iB)
      ((hW.integrable_visit hγ hf (F := fun x _ => claimed Q (N - 1 - j + 1) x) ((mc _).comp measurable_fst)
        fun x _ => hc _ x).sub iB) fun q => ?_
    simp only [hg.claimed_eq]
    exact sub_le_sub_right (hg.le _ _ _) _
  linarith

/-- The greedy policy earns exactly what `Q` claims, less the errors of `Q` along its own path. -/
theorem ret_greedy_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hQ : ∀ n, Measurable fun q : X × A => Q n q.1 q.2) (hQW : ∀ n x a, ‖Q n x a‖ₑ ≤ W n x) (hg : IsGreedy Q g) :
    E.ret x0 (E.play x0 N g hg.meas) r γ N = claimed Q N x0
      - ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
          ∫ q, E.bellmanErr r γ Q (N - 1 - j) q.1 q.2 ∂(E.visit x0 (E.play x0 N g hg.meas) j) := by
  have mc := measurable_claimed hg hQ
  have h := value_sub_ret hW hγ hr hfin mc (claimed_le_envelope hg hQW) (fun _ => rfl) (E.play x0 N g hg.meas)
  rw [h, eq_sub_iff_add_eq]
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  have hj' := Finset.mem_range.1 hj
  have e : N - 1 - j + 1 = N - j := by omega
  rw [integral_visit_det (hg.meas (N - j)) rfl (measurable_bellmanErr hr hg hQ _),
    integral_visit_det (hg.meas (N - j)) rfl
      (F := fun x a => claimed Q (N - 1 - j + 1) x - E.backup r γ (claimed Q (N - 1 - j)) x a)
      (((mc _).comp measurable_fst).sub (measurable_backup hr (mc _)))]
  congr 2 with x
  rw [bellmanErr, hg.claimed_eq, e]

/-- **Price of an imperfect `Q`.** Against any history-dependent policy `π`, the greedy policy loses at most the errors of `Q`
where greedy goes, minus the errors of `Q` where `π` goes. Over-estimates cost only on greedy's path, under-estimates only on
the competitor's. -/
theorem greedy_loss (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hQ : ∀ n, Measurable fun q : X × A => Q n q.1 q.2) (hQW : ∀ n x a, ‖Q n x a‖ₑ ≤ W n x) (hg : IsGreedy Q g)
    (π : Policy A O) :
    E.ret x0 π r γ N - E.ret x0 (E.play x0 N g hg.meas) r γ N ≤
      ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
        (∫ q, E.bellmanErr r γ Q (N - 1 - j) q.1 q.2 ∂(E.visit x0 (E.play x0 N g hg.meas) j)
          - ∫ q, E.bellmanErr r γ Q (N - 1 - j) q.1 q.2 ∂(E.visit x0 π j)) := by
  have h1 := ret_le_claimed_sub hW hγ hr hfin hQ hQW hg π
  have h2 := ret_greedy_eq hW hγ hr hfin hQ hQW hg
  simp only [mul_sub, Finset.sum_sub_distrib]
  linarith

/-- The same with absolute errors. -/
theorem greedy_loss_abs (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hQ : ∀ n, Measurable fun q : X × A => Q n q.1 q.2) (hQW : ∀ n x a, ‖Q n x a‖ₑ ≤ W n x) (hg : IsGreedy Q g)
    (π : Policy A O) :
    E.ret x0 π r γ N - E.ret x0 (E.play x0 N g hg.meas) r γ N ≤
      ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
        (∫ q, |E.bellmanErr r γ Q (N - 1 - j) q.1 q.2| ∂(E.visit x0 (E.play x0 N g hg.meas) j)
          + ∫ q, |E.bellmanErr r γ Q (N - 1 - j) q.1 q.2| ∂(E.visit x0 π j)) := by
  have h := greedy_loss hW hγ hr hfin hQ hQW hg π
  refine h.trans ?_
  refine Finset.sum_le_sum fun j _ => ?_
  refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg γ.2 j)
  have ab : ∀ (ρ : Measure (X × A)) (f : X × A → ℝ), |∫ q, f q ∂ρ| ≤ ∫ q, |f q| ∂ρ := fun ρ f =>
    abs_integral_le_integral_abs
  have h1 := (abs_le.1 (ab (E.visit x0 (E.play x0 N g hg.meas) j) fun q => E.bellmanErr r γ Q (N - 1 - j) q.1 q.2)).2
  have h2 := (abs_le.1 (ab (E.visit x0 π j) fun q => E.bellmanErr r γ Q (N - 1 - j) q.1 q.2)).1
  linarith

end Loss

section Optimal

variable {g : ℕ → X → A}

lemma measurable_Vstar (hr : Measurable r) (hg : IsGreedy (E.Qstar r γ) g) : ∀ n, Measurable (E.Vstar r γ n)
  | 0 => measurable_const
  | n + 1 => by
    have : E.Vstar r γ (n + 1) = fun x => E.backup r γ (E.Vstar r γ n) x (g (n + 1) x) :=
      funext (hg.claimed_eq n)
    rw [this]
    have hb : Measurable fun q : X × A => E.backup r γ (E.Vstar r γ n) q.1 q.2 :=
      measurable_backup hr (measurable_Vstar hr hg n)
    have hp : Measurable fun x => (x, g (n + 1) x) := measurable_id.prodMk (hg.meas _)
    exact hb.comp hp

lemma measurable_Qstar (hr : Measurable r) (hg : IsGreedy (E.Qstar r γ) g) :
    ∀ n, Measurable fun q : X × A => E.Qstar r γ n q.1 q.2
  | 0 => measurable_const
  | n + 1 => measurable_backup hr (measurable_Vstar hr hg n)

lemma Vstar_le_envelope (hW : E.Envelope r γ W) (hg : IsGreedy (E.Qstar r γ) g) : ∀ n x, ‖E.Vstar r γ n x‖ₑ ≤ W n x
  | 0, x => by simp [Vstar]
  | n + 1, x => by
    have : E.Vstar r γ (n + 1) x = E.backup r γ (E.Vstar r γ n) x (g (n + 1) x) := hg.claimed_eq n x
    rw [this]
    exact hW.backup_le (Vstar_le_envelope hW hg n) _ _

lemma Qstar_le_envelope (hW : E.Envelope r γ W) (hg : IsGreedy (E.Qstar r γ) g) : ∀ n x a, ‖E.Qstar r γ n x a‖ₑ ≤ W n x
  | 0, x, a => by simp [Qstar]
  | n + 1, x, a => hW.backup_le (Vstar_le_envelope hW hg n) _ _

lemma bellmanErr_Qstar (n : ℕ) (x : X) (a : A) : E.bellmanErr r γ (E.Qstar r γ) n x a = 0 := by
  rw [bellmanErr, claimed_Qstar, Qstar, sub_self]

/-- What any policy loses against `V*` is exactly the sum of its own one-step regrets. -/
theorem regret_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hg : IsGreedy (E.Qstar r γ) g) (π : Policy A O) :
    E.Vstar r γ N x0 - E.ret x0 π r γ N = ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ q, (E.Vstar r γ (N - 1 - j + 1) q.1 - E.Qstar r γ (N - 1 - j + 1) q.1 q.2) ∂(E.visit x0 π j) := by
  have := value_sub_ret hW hγ hr hfin (measurable_Vstar hr hg) (Vstar_le_envelope hW hg) (fun _ => rfl) π
  rw [this, add_sub_cancel_left]
  rfl

theorem ret_le_Vstar (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hg : IsGreedy (E.Qstar r γ) g) (π : Policy A O) : E.ret x0 π r γ N ≤ E.Vstar r γ N x0 := by
  have := ret_le_claimed_sub hW hγ hr hfin (measurable_Qstar hr hg) (Qstar_le_envelope hW hg) hg π
  simpa [bellmanErr_Qstar, claimed_Qstar] using this

theorem ret_play_Qstar (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hg : IsGreedy (E.Qstar r γ) g) : E.ret x0 (E.play x0 N g hg.meas) r γ N = E.Vstar r γ N x0 := by
  have := ret_greedy_eq hW hγ hr hfin (measurable_Qstar hr hg) (Qstar_le_envelope hW hg) hg
  simpa [bellmanErr_Qstar, claimed_Qstar] using this

/-! ### `Q*` prices every first action -/

/-- `π` starts with action `a`. -/
def Policy.StartsWith (π : Policy A O) (a : A) : Prop := π.act 0 = Kernel.const _ (Measure.dirac a)

lemma visit_zero {π : Policy A O} {a : A} (h : Policy.StartsWith π a) : E.visit x0 π 0 = Measure.dirac (x0, a) := by
  rw [visit, dec, h, law, Measure.compProd_const, Measure.dirac_prod_dirac, Measure.map_dirac' (E.measurable_sa x0 0)]
  rfl

theorem ret_le_Qstar (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W (N + 1) x0 ≠ ∞)
    (hg : IsGreedy (E.Qstar r γ) g) {π : Policy A O} {a : A} (hπ : Policy.StartsWith π a) :
    E.ret x0 π r γ (N + 1) ≤ E.Qstar r γ (N + 1) x0 a := by
  have h := regret_eq hW hγ hr hfin hg π
  have m : ∀ n, Measurable fun q : X × A => E.Vstar r γ n q.1 - E.Qstar r γ n q.1 q.2 := fun n =>
    ((measurable_Vstar hr hg n).comp measurable_fst).sub (measurable_Qstar hr hg n)
  rw [Finset.sum_range_succ', visit_zero hπ, integral_dirac' _ _ (m _).stronglyMeasurable] at h
  have : 0 ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ (j + 1) * ∫ q, (E.Vstar r γ (N + 1 - 1 - (j + 1) + 1) q.1
      - E.Qstar r γ (N + 1 - 1 - (j + 1) + 1) q.1 q.2) ∂(E.visit x0 π (j + 1)) := by
    refine Finset.sum_nonneg fun j _ => mul_nonneg (by positivity) (integral_nonneg fun q => sub_nonneg.2 ?_)
    exact (hg.le _ _ _).trans_eq (hg.claimed_eq _ _).symm
  simp only [pow_zero, one_mul, Nat.add_sub_cancel, Nat.sub_zero] at h this
  linarith

variable (E) in
/-- Take `a` first, then play `g`. -/
noncomputable def playAfter (x0 : X) (N : ℕ) (a : A) (g : ℕ → X → A) (hg : ∀ n, Measurable (g n)) : Policy A O :=
  Policy.det (fun k h => if k = 0 then a else g (N - k) (E.state x0 k h)) fun k => by
    by_cases h : k = 0
    · simp only [h, ite_true]; exact measurable_const
    · simp only [h, ite_false]; exact (hg _).comp (E.measurable_state x0 k)

lemma playAfter_startsWith {a : A} (hg : ∀ n, Measurable (g n)) :
    Policy.StartsWith (E.playAfter x0 N a g hg) a := by
  ext h : 1
  simp [playAfter, Policy.det, Kernel.deterministic_apply]

theorem ret_playAfter (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W (N + 1) x0 ≠ ∞)
    (hg : IsGreedy (E.Qstar r γ) g) (a : A) :
    E.ret x0 (E.playAfter x0 (N + 1) a g hg.meas) r γ (N + 1) = E.Qstar r γ (N + 1) x0 a := by
  have h := regret_eq hW hγ hr hfin hg (E.playAfter x0 (N + 1) a g hg.meas)
  have m : ∀ n, Measurable fun q : X × A => E.Vstar r γ n q.1 - E.Qstar r γ n q.1 q.2 := fun n =>
    ((measurable_Vstar hr hg n).comp measurable_fst).sub (measurable_Qstar hr hg n)
  rw [Finset.sum_range_succ', visit_zero (playAfter_startsWith hg.meas),
    integral_dirac' _ _ (m _).stronglyMeasurable, Finset.sum_eq_zero] at h
  · simp only [pow_zero, one_mul, Nat.add_sub_cancel, Nat.sub_zero, zero_add] at h
    linarith
  · intro j hj
    have hj' := Finset.mem_range.1 hj
    rw [integral_visit_det (F := fun x a => E.Vstar r γ (N + 1 - 1 - (j + 1) + 1) x
      - E.Qstar r γ (N + 1 - 1 - (j + 1) + 1) x a) (hg.meas (N + 1 - (j + 1))) (by simp [playAfter, Policy.det]) (m _),
      integral_eq_zero_of_ae, mul_zero]
    refine Filter.Eventually.of_forall fun h => ?_
    have e : N + 1 - (j + 1) = N + 1 - 1 - (j + 1) + 1 := by omega
    rw [e]
    exact sub_eq_zero.2 (hg.claimed_eq _ _)

end Optimal

end Env

end Bamdp
