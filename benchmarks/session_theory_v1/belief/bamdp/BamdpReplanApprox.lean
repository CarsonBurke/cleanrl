import BamdpReplan

/-!
# Replanning with rough values, a changing search, and a certificate from above

The agent may pick its plan by any rule that reads the whole history. What it earns is the value of any plan `p` it could have
held from the start, plus what each later change of plan added (`ret_follow_eq`, exact). So all that matters is how the plan
chosen at a step compares with the one it replaces, at the states the agent really meets. Rough values, a search over a changing
subset of plans, and slack in the maximisation are all read off that one identity.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {X A O P : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O] [MeasurableSpace P]

namespace Env

variable (E : Env X A O) (r : O → ℝ) (γ : ℝ≥0) (F : Plans P X A) (x0 : X) (N : ℕ)

/-- Live for `N` steps, at step `k` playing the first action of the plan `c k` chosen from the history. -/
noncomputable def follow (c : ∀ k, Hist A O k → P) (hc : ∀ k, Measurable (c k)) : Policy A O :=
  Policy.det (fun k h => F.act (N - k) (c k h) (E.state x0 k h)) fun k =>
    (F.act_meas _).comp ((hc k).prodMk (E.measurable_state x0 k))

/-- The plan in hand before choosing at step `k`: `p` at the start, later the rest of the plan chosen one step ago. -/
def held (c : ∀ k, Hist A O k → P) (p : P) : ∀ k, Hist A O k → P
  | 0, _ => p
  | k + 1, h => F.next (N - (k + 1)) (c k (Fin.init h)) (E.state x0 (k + 1) h)

/-- The choices of an agent that at each step reads the steps left, the state and the plan in hand. -/
def choices (σ : ℕ → X → P → P) (p : P) : ∀ k, Hist A O k → P
  | 0, _ => σ N x0 p
  | k + 1, h => σ (N - (k + 1)) (E.state x0 (k + 1) h)
      (F.next (N - (k + 1)) (choices σ p k (Fin.init h)) (E.state x0 (k + 1) h))

lemma choices_eq (σ : ℕ → X → P → P) (p : P) (k : ℕ) (h : Hist A O k) :
    E.choices F x0 N σ p k h = σ (N - k) (E.state x0 k h) (E.held F x0 N (E.choices F x0 N σ p) p k h) := by
  cases k <;> rfl

variable {E r γ F x0 N} {W : ℕ → X → ℝ≥0∞}

/-- Expectation of a function of the next history, split at the last observation. -/
lemma Envelope.integral_step (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {π : Policy A O} {k m : ℕ}
    (hfin : W (m + 1 + k) x0 ≠ ∞) {f : Hist A O (k + 1) → ℝ} (hf : Measurable f)
    (hfW : ∀ h, ‖f h‖ₑ ≤ W m (E.state x0 (k + 1) h)) :
    ∫ p, ∫ o, (r o + γ * f (snoc (p, o))) ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k)
      = ∫ p, ∫ o, r o ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 π k) + γ * ∫ h, f h ∂(E.law x0 π (k + 1)) := by
  have iR := hW.integrable_reward (π := π) hγ hr hfin
  have hfin' : W (m + (k + 1)) x0 ≠ ∞ := by rwa [show m + (k + 1) = m + 1 + k by ring]
  have iF : Integrable f (E.law x0 π (k + 1)) :=
    ⟨hf.aestronglyMeasurable, lt_of_le_of_lt (lintegral_mono hfW) (lt_top_of_pow_mul hγ (hW.state_le _ m) hfin')⟩
  have iN : Integrable (fun q : (Hist A O k × A) × O => f (snoc q)) (E.dec x0 π k ⊗ₘ E.obsAt x0 k) := by
    rwa [law_succ, integrable_map_measure hf.aestronglyMeasurable measurable_snoc.aemeasurable] at iF
  rw [integral_law_succ k hf iN]
  have a1 := Measure.integral_compProd (iR.add (iN.const_mul (γ : ℝ)))
  have a2 := integral_add iR (iN.const_mul (γ : ℝ))
  have a3 := Measure.integral_compProd iR
  have a4 := Measure.integral_compProd iN
  rw [integral_const_mul, a3, a4] at a2
  exact a1.symm.trans a2

variable [Countable P] [MeasurableSingletonClass P] {c : ∀ k, Hist A O k → P} {p : P}

lemma measurable_held (hc : ∀ k, Measurable (c k)) : ∀ k, Measurable (E.held F x0 N c p k)
  | 0 => measurable_const
  | k + 1 => by
    have h : Measurable fun q : X × P => F.next (N - (k + 1)) q.2 q.1 :=
      measurable_from_prod_countable_left fun p => F.next_meas _ p
    exact h.comp ((E.measurable_state x0 (k + 1)).prodMk ((hc k).comp measurable_init))

lemma measurable_choices {σ : ℕ → X → P → P} (hσ : ∀ n, Measurable fun q : X × P => σ n q.1 q.2) :
    ∀ k, Measurable (E.choices F x0 N σ p k)
  | 0 => measurable_const
  | k + 1 => by
    have h : Measurable fun q : X × P => F.next (N - (k + 1)) q.2 q.1 :=
      measurable_from_prod_countable_left fun p => F.next_meas _ p
    have hs := E.measurable_state (A := A) (O := O) x0 (k + 1)
    exact (hσ _).comp (hs.prodMk (h.comp (hs.prodMk ((measurable_choices hσ k).comp measurable_init))))

lemma measurable_planV_at (hr : Measurable r) {k : ℕ} (n : ℕ) {q : Hist A O k → P} (hq : Measurable q) :
    Measurable fun h => E.planV r γ F n (E.state x0 k h) (q h) :=
  (measurable_planV hr n).comp ((E.measurable_state x0 k).prodMk hq)

lemma integrable_planV_at (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞) {π : Policy A O}
    {k : ℕ} (hk : k ≤ N) {q : Hist A O k → P} (hq : Measurable q) :
    Integrable (fun h => E.planV r γ F (N - k) (E.state x0 k h) (q h)) (E.law x0 π k) :=
  ⟨(measurable_planV_at hr _ hq).aestronglyMeasurable, lt_of_le_of_lt (lintegral_mono fun _ => planV_le_envelope hW _ _ _)
    (lt_top_of_pow_mul hγ (hW.state_le k (N - k)) (by rwa [Nat.sub_add_cancel hk]))⟩

/-- Value promised by the chosen plan: the reward now, then the value of the plan in hand at the next step. -/
lemma integral_planV_step (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hc : ∀ k, Measurable (c k)) {k : ℕ} (hk : k < N) :
    ∫ h, E.planV r γ F (N - k) (E.state x0 k h) (c k h) ∂(E.law x0 (E.follow F x0 N c hc) k)
      = ∫ p, ∫ o, r o ∂(E.obs (E.sa x0 k p)) ∂(E.dec x0 (E.follow F x0 N c hc) k)
        + γ * ∫ h, E.planV r γ F (N - (k + 1)) (E.state x0 (k + 1) h) (E.held F x0 N c p (k + 1) h)
            ∂(E.law x0 (E.follow F x0 N c hc) (k + 1)) := by
  have mf := measurable_planV_at (E := E) (F := F) (γ := γ) (x0 := x0) hr (N - (k + 1))
    (measurable_held (E := E) (F := F) (x0 := x0) (N := N) (p := p) hc (k + 1))
  rw [← hW.integral_step hγ hr (m := N - (k + 1)) (by rwa [show N - (k + 1) + 1 + k = N by omega]) mf
    fun h => planV_le_envelope hW _ _ _]
  have mg : Measurable fun h : Hist A O k => F.act (N - k) (c k h) (E.state x0 k h) :=
    (F.act_meas _).comp ((hc k).prodMk (E.measurable_state x0 k))
  have mi : StronglyMeasurable fun q : (Hist A O k × A) × O => r q.2
      + γ * E.planV r γ F (N - (k + 1)) (E.state x0 (k + 1) (snoc q)) (E.held F x0 N c p (k + 1) (snoc q)) :=
    ((hr.comp measurable_snd).add ((mf.comp measurable_snoc).const_mul _)).stronglyMeasurable
  have mk := mi.integral_kernel_prod_right' (κ := E.obsAt x0 k)
  have hd : E.dec x0 (E.follow F x0 N c hc) k = (E.law x0 (E.follow F x0 N c hc) k).map
      fun h => (h, F.act (N - k) (c k h) (E.state x0 k h)) := by
    rw [dec, follow, Policy.det, Measure.compProd_deterministic]
  rw [hd]
  refine Eq.trans ?_ (integral_map (measurable_id.prodMk mg).aemeasurable mk.aestronglyMeasurable).symm
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  have e : N - k = N - (k + 1) + 1 := by omega
  simp only [id, held, state_snoc, init_snoc, sa, e]
  rfl

/-- **Exact accounting for changes of plan.** Whatever rule picks the plans, the return is the value of any one plan `p`, plus
the value added at each step by choosing `c` over the plan in hand, had the agent held `p` at the start. -/
theorem ret_follow_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hc : ∀ k, Measurable (c k)) (p : P) :
    E.ret x0 (E.follow F x0 N c hc) r γ N = E.planV r γ F N x0 p
      + ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
          ∫ h, (E.planV r γ F (N - j) (E.state x0 j h) (c j h)
            - E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c p j h)) ∂(E.law x0 (E.follow F x0 N c hc) j) := by
  have key : ∀ k ≤ N, E.ret x0 (E.follow F x0 N c hc) r γ k
      + γ ^ k * ∫ h, E.planV r γ F (N - k) (E.state x0 k h) (E.held F x0 N c p k h) ∂(E.law x0 (E.follow F x0 N c hc) k)
      = E.planV r γ F N x0 p + ∑ j ∈ Finset.range k, (γ : ℝ) ^ j *
          ∫ h, (E.planV r γ F (N - j) (E.state x0 j h) (c j h)
            - E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c p j h)) ∂(E.law x0 (E.follow F x0 N c hc) j) := by
    intro k
    induction k with
    | zero => intro _; simp [ret, held, state]
    | succ k ih =>
      intro hk
      have hk' : k < N := hk
      rw [Finset.sum_range_succ, ← add_assoc, ← ih hk'.le, integral_sub (integrable_planV_at hW hγ hr hfin hk'.le (hc k))
        (integrable_planV_at hW hγ hr hfin hk'.le (measurable_held hc k)), integral_planV_step (p := p) hW hγ hr hfin hc hk',
        hW.ret_succ hγ hr (m := N - (k + 1)) (by rwa [show N - (k + 1) + 1 + k = N by omega])]
      ring
  have := key N le_rfl
  simpa [planV] using this

/-- `planV` is what it says: never changing plan earns exactly the plan's value. -/
theorem ret_never_change (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞) (p : P) :
    E.ret x0 (E.follow F x0 N (E.choices F x0 N (fun _ _ q => q) p) (measurable_choices fun _ => measurable_snd)) r γ N
      = E.planV r γ F N x0 p := by
  rw [ret_follow_eq hW hγ hr hfin _ p, Finset.sum_eq_zero, add_zero]
  refine fun j _ => mul_eq_zero_of_right _ (integral_eq_zero_of_ae (Filter.Eventually.of_forall fun h => ?_))
  exact sub_eq_zero.2 (congrArg _ (choices_eq E F x0 N (fun _ _ q => q) p j h))

/-- **The price of worse choices.** If at step `j` the chosen plan falls short of the plan in hand by at most `e j`, at almost
every history the agent itself meets, the return falls short of `p` by at most the expected discounted sum. -/
theorem planV_sub_le_ret (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hc : ∀ k, Measurable (c k)) (p : P) {e : ∀ k, Hist A O k → ℝ}
    (hi : ∀ j < N, Integrable (e j) (E.law x0 (E.follow F x0 N c hc) j))
    (he : ∀ j < N, ∀ᵐ h ∂(E.law x0 (E.follow F x0 N c hc) j), E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c p j h)
      ≤ E.planV r γ F (N - j) (E.state x0 j h) (c j h) + e j h) :
    E.planV r γ F N x0 p - ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * ∫ h, e j h ∂(E.law x0 (E.follow F x0 N c hc) j)
      ≤ E.ret x0 (E.follow F x0 N c hc) r γ N := by
  rw [ret_follow_eq hW hγ hr hfin hc p, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  refine add_le_add_right (Finset.sum_le_sum fun j hj => ?_) _
  have hj' := Finset.mem_range.1 hj
  rw [← mul_neg, ← integral_neg]
  refine mul_le_mul_of_nonneg_left (integral_mono_ae (hi j hj').neg
    ((integrable_planV_at hW hγ hr hfin hj'.le (hc j)).sub (integrable_planV_at hW hγ hr hfin hj'.le (measurable_held hc j)))
    ?_) (by positivity)
  filter_upwards [he j hj'] with h hh
  exact neg_le_sub_iff_le_add.2 hh

/-- **No search over all plans is needed.** It is enough that each chosen plan is worth at least the rest of the one before.
At the start that asks for `p` to be no better than the first choice. -/
theorem planV_le_ret_of_keeps (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hc : ∀ k, Measurable (c k)) (p : P)
    (hk : ∀ j < N, ∀ᵐ h ∂(E.law x0 (E.follow F x0 N c hc) j), E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c p j h)
      ≤ E.planV r γ F (N - j) (E.state x0 j h) (c j h)) :
    E.planV r γ F N x0 p ≤ E.ret x0 (E.follow F x0 N c hc) r γ N := by
  simpa using planV_sub_le_ret hW hγ hr hfin hc p (e := fun _ _ => 0) (fun _ _ => integrable_zero _ _ _)
    (by simpa only [add_zero] using hk)

/-- **Choosing by estimates.** `est` may read the history and need not beat anything but the plan in hand, up to `δ`. What
counts is how much it flatters the plan chosen (`up`) and slights the plan in hand (`down`), where the agent goes. -/
theorem planV_sub_le_ret_of_est (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hc : ∀ k, Measurable (c k)) (p : P) {est : ∀ k, Hist A O k → P → ℝ} {up down δ : ∀ k, Hist A O k → ℝ}
    (hi : ∀ j < N, Integrable (fun h => up j h + down j h + δ j h) (E.law x0 (E.follow F x0 N c hc) j))
    (hs : ∀ j < N, ∀ᵐ h ∂(E.law x0 (E.follow F x0 N c hc) j), est j h (E.held F x0 N c p j h) ≤ est j h (c j h) + δ j h)
    (ho : ∀ j < N, ∀ᵐ h ∂(E.law x0 (E.follow F x0 N c hc) j),
      est j h (c j h) - E.planV r γ F (N - j) (E.state x0 j h) (c j h) ≤ up j h)
    (hu : ∀ j < N, ∀ᵐ h ∂(E.law x0 (E.follow F x0 N c hc) j),
      E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c p j h) - est j h (E.held F x0 N c p j h) ≤ down j h) :
    E.planV r γ F N x0 p
        - ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * ∫ h, (up j h + down j h + δ j h) ∂(E.law x0 (E.follow F x0 N c hc) j)
      ≤ E.ret x0 (E.follow F x0 N c hc) r γ N := by
  refine planV_sub_le_ret hW hγ hr hfin hc p hi fun j hj => ?_
  filter_upwards [hs j hj, ho j hj, hu j hj] with h h1 h2 h3
  linarith

/-- **Replanning by estimates within `ε n x` of the truth.** The best plan's value is kept up to twice the error met on the way:
`ε` is averaged over the agent's own states only. The factor `2` is sharp: `two_eps_sharp`. -/
theorem planV_sub_two_eps_le_ret_replan (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    {est : ℕ → X → P → ℝ} {b : ℕ → X → P} (hb : IsGreedy est b) {ε : ℕ → X → ℝ}
    (hε : ∀ n x p, |est n x p - E.planV r γ F n x p| ≤ ε n x)
    (hi : ∀ j < N, Integrable (fun h => ε (N - j) (E.state x0 j h))
      (E.law x0 (E.play x0 N (fun n x => F.act n (b n x) x) fun n => (F.act_meas n).comp ((hb.meas n).prodMk measurable_id)) j))
    (p : P) :
    E.planV r γ F N x0 p - 2 * ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * ∫ h, ε (N - j) (E.state x0 j h)
        ∂(E.law x0 (E.play x0 N (fun n x => F.act n (b n x) x) fun n => (F.act_meas n).comp ((hb.meas n).prodMk measurable_id)) j)
      ≤ E.ret x0 (E.play x0 N (fun n x => F.act n (b n x) x) fun n => (F.act_meas n).comp ((hb.meas n).prodMk measurable_id))
          r γ N := by
  have hc : ∀ k, Measurable fun h : Hist A O k => b (N - k) (E.state x0 k h) := fun k =>
    (hb.meas _).comp (E.measurable_state x0 k)
  have h := planV_sub_le_ret (F := F) hW hγ hr hfin hc p (e := fun j h => 2 * ε (N - j) (E.state x0 j h))
    (fun j hj => (hi j hj).const_mul 2) fun j _ => Filter.Eventually.of_forall fun h => by
      have h1 := abs_le.1 (hε (N - j) (E.state x0 j h) (b (N - j) (E.state x0 j h)))
      have h2 := abs_le.1 (hε (N - j) (E.state x0 j h) (E.held F x0 N (fun k h => b (N - k) (E.state x0 k h)) p j h))
      have h3 := hb.le (N - j) (E.state x0 j h) (E.held F x0 N (fun k h => b (N - k) (E.state x0 k h)) p j h)
      linarith [h1.2, h2.1]
  refine le_trans (le_of_eq ?_) h
  rw [Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, mul_left_comm]
  rfl

/-! ### A bound from above -/

omit [Countable P] [MeasurableSingletonClass P] in
/-- What any policy earns, exactly: the claim of any `V`, plus the one-step improvements on `V` met by that policy. -/
theorem ret_eq_add_improve (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞) {V : ℕ → X → ℝ}
    (hV : ∀ n, Measurable (V n)) (hVW : ∀ n x, ‖V n x‖ₑ ≤ W n x) (h0 : ∀ x, V 0 x = 0) (π : Policy A O) :
    E.ret x0 π r γ N = V N x0 + ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ q, (E.backup r γ (V (N - 1 - j)) q.1 q.2 - V (N - 1 - j + 1) q.1) ∂(E.visit x0 π j) := by
  rw [value_sub_ret hW hγ hr hfin hV hVW h0 π, add_assoc, ← Finset.sum_add_distrib, Finset.sum_eq_zero, add_zero]
  refine fun j _ => ?_
  refine (mul_add _ _ _).symm.trans (mul_eq_zero_of_right _ (eq_neg_iff_add_eq_zero.1 ?_))
  rw [← integral_neg]
  simp only [neg_sub]

variable {b : ℕ → X → P}

/-- **The gap to any competitor, exactly.** Two sources, with `claimed planV` the best plan's value: one-step improvements on
it that the competitor meets, and value lost by the agent's own choices against holding the best plan at the start. -/
theorem ret_sub_ret_follow_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hb : IsGreedy (E.planV r γ F) b) (hc : ∀ k, Measurable (c k)) (π : Policy A O) :
    E.ret x0 π r γ N - E.ret x0 (E.follow F x0 N c hc) r γ N = ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      (∫ q, (E.backup r γ (claimed (E.planV r γ F) (N - 1 - j)) q.1 q.2 - claimed (E.planV r γ F) (N - 1 - j + 1) q.1)
          ∂(E.visit x0 π j)
        + ∫ h, (E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c (b N x0) j h)
          - E.planV r γ F (N - j) (E.state x0 j h) (c j h)) ∂(E.law x0 (E.follow F x0 N c hc) j)) := by
  have e : claimed (E.planV r γ F) N x0 = E.planV r γ F N x0 (b N x0) := by
    cases N with
    | zero => rfl
    | succ n => exact hb.claimed_eq n x0
  rw [ret_eq_add_improve hW hγ hr hfin (measurable_claimed hb (measurable_planV hr))
    (claimed_le_envelope hb (planV_le_envelope hW)) (fun _ => rfl) π, ret_follow_eq hW hγ hr hfin hc (b N x0), e,
    add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← mul_sub, sub_eq_add_neg, ← integral_neg]
  simp only [neg_sub]

/-- **Near-optimality from one-step lookahead.** If no action at any state improves on the best plan's value by more than `ρ n`,
then nobody beats the agent by more than the summed `ρ` and the summed loss of its own choices. -/
theorem ret_sub_ret_follow_le (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hb : IsGreedy (E.planV r γ F) b) (hc : ∀ k, Measurable (c k)) {ρ : ℕ → ℝ}
    (hρ : ∀ n < N, ∀ x a, E.backup r γ (claimed (E.planV r γ F) n) x a - claimed (E.planV r γ F) (n + 1) x ≤ ρ n)
    (π : Policy A O) :
    E.ret x0 π r γ N - E.ret x0 (E.follow F x0 N c hc) r γ N ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      (ρ (N - 1 - j) + ∫ h, (E.planV r γ F (N - j) (E.state x0 j h) (E.held F x0 N c (b N x0) j h)
          - E.planV r γ F (N - j) (E.state x0 j h) (c j h)) ∂(E.law x0 (E.follow F x0 N c hc) j)) := by
  rw [ret_sub_ret_follow_eq hW hγ hr hfin hb hc π]
  refine Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (add_le_add_left ?_ _) (by positivity)
  have hj' := Finset.mem_range.1 hj
  have hf : W (N - 1 - j + 1 + j) x0 ≠ ∞ := by rwa [show N - 1 - j + 1 + j = N by omega]
  have mc := measurable_claimed hb (measurable_planV (E := E) (γ := γ) (F := F) hr)
  have hcW := claimed_le_envelope hb (planV_le_envelope (F := F) hW)
  have i := (hW.integrable_visit (π := π) hγ hf (measurable_backup hr (mc (N - 1 - j))) fun x a => hW.backup_le (hcW _) x a).sub
    (hW.integrable_visit hγ hf (F := fun x _ => claimed (E.planV r γ F) (N - 1 - j + 1) x) ((mc _).comp measurable_fst)
      fun x _ => hcW _ x)
  refine (integral_mono i (integrable_const (ρ (N - 1 - j))) fun q => hρ _ (by omega) _ _).trans_eq ?_
  simp

omit [Countable P] [MeasurableSingletonClass P] in
/-- **A certificate read on the agent's own path.** Let `U` never be improved on by one step of lookahead. Then `U` is above
every policy, and any agent `π'` loses at most the drops of `U` it meets itself. -/
theorem ret_le_of_no_improvement (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞) {U : ℕ → X → ℝ}
    (hU : ∀ n, Measurable (U n)) (hUW : ∀ n x, ‖U n x‖ₑ ≤ W n x) (h0 : ∀ x, U 0 x = 0)
    (hs : ∀ n x a, E.backup r γ (U n) x a ≤ U (n + 1) x) (π π' : Policy A O) :
    E.ret x0 π r γ N ≤ U N x0 ∧ E.ret x0 π r γ N - E.ret x0 π' r γ N ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ q, (U (N - 1 - j + 1) q.1 - E.backup r γ (U (N - 1 - j)) q.1 q.2) ∂(E.visit x0 π' j) := by
  have h : E.ret x0 π r γ N ≤ U N x0 := by
    rw [value_sub_ret hW hγ hr hfin hU hUW h0 π]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => mul_nonneg (by positivity)
      (integral_nonneg fun q => sub_nonneg.2 (hs _ _ _)))
  refine ⟨h, ?_⟩
  have := value_sub_ret hW hγ hr hfin hU hUW h0 π'
  linarith

/-! ### Two small worlds: the factor two is sharp, and looking only at one's own path is not enough -/

omit [Countable P] [MeasurableSingletonClass P] in
lemma bounded_ne_top (a : ℝ) (n : ℕ) : ‖a‖ₑ * ∑ i ∈ Finset.range n, (γ : ℝ≥0∞) ^ i ≠ ∞ :=
  ENNReal.mul_ne_top eNorm_ne_top (ENNReal.sum_ne_top.2 fun _ _ => ENNReal.pow_ne_top ENNReal.coe_ne_top)

omit [Countable P] [MeasurableSingletonClass P] in
/-- Bounded rewards always have a growth bound. -/
lemma envelope_of_bounded {C : ℝ≥0∞} (hC : ∀ o, ‖r o‖ₑ ≤ C) :
    E.Envelope r γ fun n _ => C * ∑ i ∈ Finset.range n, (γ : ℝ≥0∞) ^ i where
  meas _ := measurable_const
  step n x a := by
    refine (lintegral_mono fun o => add_le_add_left (hC o) _).trans_eq ?_
    rw [lintegral_const, measure_univ, mul_one, Finset.sum_range_succ', mul_add, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    simp only [pow_succ, pow_zero, mul_one]
    rw [add_comm]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring

/-- A known world with two states and two actions: the action is the next state, and the observation is `f state action`. -/
noncomputable def small (f : Bool → Bool → Bool) : Env Bool Bool Bool where
  obs := Kernel.deterministic (fun q => f q.1 q.2) (measurable_of_countable _)
  markov := inferInstance
  step _ a _ := a
  step_meas := measurable_of_countable _

lemma small_backup (f : Bool → Bool → Bool) (r : Bool → ℝ) (V : Bool → ℝ) (x a : Bool) :
    (small f).backup r γ V x a = r (f x a) + γ * V a := by
  simp [backup, small, Kernel.deterministic_apply]

/-- Two plans: `true` always plays `true`; `false` plays `false` once and then turns into `true`. -/
def delay : Plans Bool Bool Bool where
  act _ p _ := p
  next _ _ _ := true
  act_meas _ := measurable_fst
  next_meas _ _ := measurable_const

/-- One plan: always play `a`. -/
def always (a : Bool) : Plans Unit Bool Bool where
  act _ _ _ := a
  next _ _ _ := ()
  act_meas _ := measurable_const
  next_meas _ _ := measurable_const

/-- **The factor `2` cannot be lowered, at any horizon, discount or error.** Estimates are off by `ε` at most, the agent
maximises them, and it ends exactly `2 ε` per step below the best plan. -/
theorem two_eps_sharp (ε : ℝ≥0) (hγ : 0 < γ) (N : ℕ) :
    ∃ (E : Env Bool Bool Bool) (r : Bool → ℝ) (F : Plans Bool Bool Bool) (est : ℕ → Bool → Bool → ℝ) (b : ℕ → Bool → Bool)
      (hb : IsGreedy est b), (∀ n x p, |est n x p - E.planV r γ F n x p| ≤ ε) ∧
        (∀ x p, E.planV r γ F N x p ≤ E.planV r γ F N x true) ∧
        ∀ x, E.ret x (E.play x N (fun n x => F.act n (b n x) x) fun n => (F.act_meas n).comp ((hb.meas n).prodMk measurable_id))
          r γ N = E.planV r γ F N x true - 2 * ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * ε := by
  let r : Bool → ℝ := fun o => if o then 2 * ε else 0
  let E := small fun _ a => a
  have hr : Measurable r := measurable_of_countable _
  have hV : ∀ n x, E.planV r γ delay (n + 1) x false = E.planV r γ delay (n + 1) x true - 2 * ε := by
    intro n x
    have h : E.planV r γ delay n false true = E.planV r γ delay n true true := by
      cases n <;> simp [planV, E, small_backup, delay]
    have h1 : E.planV r γ delay (n + 1) x false = r false + γ * E.planV r γ delay n false true := small_backup _ _ _ _ _
    have h2 : E.planV r γ delay (n + 1) x true = r true + γ * E.planV r γ delay n true true := small_backup _ _ _ _ _
    rw [h1, h2, h]
    simp [r]
  have he : (0 : ℝ) ≤ ε := ε.2
  let est : ℕ → Bool → Bool → ℝ := fun n x _ => if n = 0 then 0 else E.planV r γ delay n x true - ε
  have hb : IsGreedy est fun _ _ => false := ⟨fun _ => measurable_const, fun _ _ _ => le_rfl⟩
  refine ⟨E, r, delay, est, fun _ _ => false, hb, fun n x p => ?_, fun x p => ?_, fun x => ?_⟩
  · cases n with
    | zero => simp [est, planV]
    | succ n =>
      cases p
      · simp only [est, hV, Nat.succ_ne_zero, ite_false]
        rw [show E.planV r γ delay (n + 1) x true - ε - (E.planV r γ delay (n + 1) x true - 2 * ε) = ε by ring, abs_of_nonneg he]
      · simp only [est, Nat.succ_ne_zero, ite_false]
        rw [sub_sub_cancel_left, abs_neg, abs_of_nonneg he]
  · cases p
    · cases N with
      | zero => simp [planV]
      | succ n => rw [hV]; linarith
    · exact le_rfl
  · have hW : E.Envelope r γ _ := envelope_of_bounded (C := ‖2 * (ε : ℝ)‖ₑ) fun o => by cases o <;> simp [r]
    have h := ret_follow_eq (N := N) (x0 := x) (F := delay) (c := fun _ _ => false) hW hγ hr
      (bounded_ne_top _ _) (fun _ => measurable_const) true
    refine h.trans ?_
    rw [sub_eq_add_neg, Finset.mul_sum, ← Finset.sum_neg_distrib]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' := Finset.mem_range.1 hj
    have e : N - j = N - (j + 1) + 1 := by omega
    have hh : ∀ h : Hist Bool Bool j, E.held delay x N (fun _ _ => false) true j h = true := by
      intro h; cases j <;> rfl
    simp only [hh, e, hV, sub_sub_cancel_left, integral_const, probReal_univ, one_smul]
    ring

omit [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P] in
/-- Under a deterministic rule the last recorded action is the one the rule gives. -/
lemma ae_last_action [MeasurableEq A] {f : ∀ k, Hist A O k → A} (hf : ∀ k, Measurable (f k)) (k : ℕ) :
    ∀ᵐ τ ∂(E.law x0 (Policy.det f hf) (k + 1)), (τ (Fin.last k)).1 = f k (Fin.init τ) := by
  have m1 : Measurable fun τ : Hist A O (k + 1) => (τ (Fin.last k)).1 := (measurable_pi_apply _).fst
  have m2 : Measurable fun τ : Hist A O (k + 1) => f k (Fin.init τ) := (hf k).comp measurable_init
  rw [law_succ, ae_map_iff measurable_snoc.aemeasurable (measurableSet_eq_fun m1 m2)]
  simp only [snoc_last, init_snoc]
  have h : ∀ᵐ p ∂(E.dec x0 (Policy.det f hf) k), p.2 = f k p.1 := by
    have m3 : Measurable fun p : Hist A O k × A => f k p.1 := (hf k).comp measurable_fst
    rw [dec, Policy.det, Measure.compProd_deterministic,
      ae_map_iff (f := fun h => (h, f k h)) (measurable_id.prodMk (hf k)).aemeasurable (measurableSet_eq_fun measurable_snd m3)]
    exact Filter.Eventually.of_forall fun _ => rfl
  refine ae_of_ae_map (f := Prod.fst) (p := fun p : Hist A O k × A => p.2 = f k p.1) measurable_fst.aemeasurable ?_
  change ∀ᵐ p ∂(Measure.fst _), _
  rwa [Measure.fst_compProd]

/-- **Seeing no improvement on one's own path proves nothing.** The agent knows its plan's value exactly, and at every state it
meets no action improves on that value by one step of lookahead. Yet another policy earns more, by any amount `L`. The
improvement sits at a state the agent never enters. So `ret_sub_ret_follow_le` must look at all states, and
`ret_le_of_no_improvement` needs a `U` that is never improved on anywhere. -/
theorem own_path_not_enough (L : ℝ) (hγ : 0 < γ) :
    ∃ (E : Env Bool Bool Bool) (r : Bool → ℝ) (F : Plans Unit Bool Bool) (hc : ∀ k, Measurable fun _ : Hist Bool Bool k => ()),
      (∀ j < 2, ∀ᵐ h ∂(E.law false (E.follow F false 2 (fun _ _ => ()) hc) j), ∀ a,
        E.backup r γ (claimed (E.planV r γ F) (2 - 1 - j)) (E.state false j h) a
          = claimed (E.planV r γ F) (2 - 1 - j + 1) (E.state false j h)) ∧
      ∃ π : Policy Bool Bool, E.ret false π r γ 2 = E.ret false (E.follow F false 2 (fun _ _ => ()) hc) r γ 2 + L := by
  let r : Bool → ℝ := fun o => if o then L / γ else 0
  let E := small fun x a => x && a
  have hr : Measurable r := measurable_of_countable _
  have hW : E.Envelope r γ _ := envelope_of_bounded (C := ‖L / (γ : ℝ)‖ₑ) fun o => by cases o <;> simp [r]
  have hfin : ‖L / (γ : ℝ)‖ₑ * ∑ i ∈ Finset.range 2, (γ : ℝ≥0∞) ^ i ≠ ∞ := bounded_ne_top _ _
  have hγ' : (γ : ℝ) ≠ 0 := by exact_mod_cast hγ.ne'
  have h0 : ∀ n x p, E.planV r γ (always false) n x p = 0 := by
    intro n
    induction n with
    | zero => intros; rfl
    | succ n ih => intro x p; simp only [planV, ih]; simp [E, small_backup, always, r]
  have hc0 : ∀ n x, claimed (E.planV r γ (always false)) n x = 0 := by
    intro n x
    cases n with
    | zero => rfl
    | succ n => simp [claimed, h0]
  have hc : ∀ k, Measurable fun _ : Hist Bool Bool k => () := fun _ => measurable_const
  refine ⟨E, r, always false, hc, fun j hj => ?_, E.follow (always true) false 2 (fun _ _ => ()) hc, ?_⟩
  · have hs : ∀ᵐ h ∂(E.law false (E.follow (always false) false 2 (fun _ _ => ()) hc) j), E.state false j h = false := by
      cases j with
      | zero => exact Filter.Eventually.of_forall fun _ => rfl
      | succ j =>
        filter_upwards [ae_last_action (E := E) (x0 := false) (fun k => ((always false).act_meas (2 - k)).comp
          ((hc k).prodMk (E.measurable_state false k))) j] with h hh
        exact hh
    filter_upwards [hs] with h hh a
    simp only [funext (hc0 (2 - 1 - j)), hc0, hh]
    simp [E, small_backup, r]
  · have h1 := ret_follow_eq (x0 := false) (F := always false) hW hγ hr hfin hc ()
    have h2 := ret_follow_eq (x0 := false) (F := always true) hW hγ hr hfin hc ()
    rw [h1, h2]
    simp only [sub_self, integral_zero, mul_zero, Finset.sum_const_zero, h0]
    simp [planV, E, small_backup, always, r]
    field_simp

end Env

/-! ### Try an action for a while, then settle -/

/-- The family of `probe.py`. Plan `(a, m)` plays `a` now and `m` more times, then settles for good on what `best` says at that
moment. A settled plan is one whose `m` is at least the steps left, so the rest of a plan is again in the family. -/
def trySettle {best : X → A} (hbest : Measurable best) : Plans (A × ℕ) X A where
  act _ p _ := p.1
  next n p x := if p.2 = 0 then (best x, n) else (p.1, p.2 - 1)
  act_meas _ := measurable_fst.fst
  next_meas n p := by
    by_cases h : p.2 = 0
    · simp only [h, ite_true]; exact hbest.prodMk measurable_const
    · simp only [h, ite_false]; exact measurable_const

/-- Discounted number of steps, `1 + γ + ... + γ ^ (n - 1)`. It is `n` when `γ = 1`. -/
noncomputable def disc (γ : ℝ≥0) (n : ℕ) : ℝ := ∑ i ∈ Finset.range n, (γ : ℝ) ^ i

lemma disc_succ (γ : ℝ≥0) (n : ℕ) : disc γ (n + 1) = 1 + γ * disc γ n := by
  rw [disc, Finset.sum_range_succ', disc, Finset.mul_sum, pow_zero, add_comm]
  simp only [pow_succ']

lemma disc_nonneg (γ : ℝ≥0) (n : ℕ) : 0 ≤ disc γ n := Finset.sum_nonneg fun _ _ => by positivity

@[simp] lemma disc_zero (γ : ℝ≥0) : disc γ 0 = 0 := by simp [disc]

lemma disc_add (γ : ℝ≥0) (m k : ℕ) : disc γ (m + k) = disc γ m + γ ^ m * disc γ k := by
  rw [disc, Finset.sum_range_add, disc, disc, Finset.mul_sum]
  simp only [pow_add]

lemma pow_mul_disc_le (γ : ℝ≥0) (n m : ℕ) : (γ : ℝ) ^ m * disc γ (n - m) ≤ disc γ n := by
  rcases le_total m n with h | h
  · conv_rhs => rw [← Nat.add_sub_cancel' h, disc_add]
    exact le_add_of_nonneg_left (disc_nonneg _ _)
  · rw [Nat.sub_eq_zero_of_le h, disc_zero, mul_zero]; exact disc_nonneg _ _

namespace Env

variable {E : Env X A O} {r : O → ℝ} {γ : ℝ≥0} {best : X → A} {hbest : Measurable best}

/-- Trying longer than the life left is the same as trying to the end. -/
lemma planV_trySettle_min : ∀ n x a m,
    E.planV r γ (trySettle hbest) n x (a, m) = E.planV r γ (trySettle hbest) n x (a, min m n)
  | 0, _, _, _ => rfl
  | n + 1, x, a, 0 => by simp
  | n + 1, x, a, m + 1 => by
    have h : min (m + 1) (n + 1) = min m n + 1 := by omega
    simp only [planV, trySettle, h, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
    congr 1
    funext x'
    exact planV_trySettle_min n x' a m

/-- The family is infinite, but a best plan always exists and can be picked measurably. -/
theorem exists_greedy_trySettle [Finite A] [Nonempty A] [MeasurableSingletonClass A] (hr : Measurable r) :
    ∃ b, IsGreedy (E.planV r γ (trySettle hbest)) b := by
  have key : ∀ n, ∃ g : X → A × ℕ, Measurable g ∧
      ∀ x p, E.planV r γ (trySettle hbest) n x p ≤ E.planV r γ (trySettle hbest) n x (g x) := by
    intro n
    obtain ⟨g, hg⟩ := exists_greedy (A := A × Fin (n + 1)) (Q := fun _ x i => E.planV r γ (trySettle hbest) n x (i.1, i.2))
      fun _ i => (measurable_planV hr n).comp (measurable_id.prodMk measurable_const)
    refine ⟨fun x => ((g 0 x).1, ((g 0 x).2 : ℕ)), (measurable_of_countable fun i : A × Fin (n + 1) => (i.1, (i.2 : ℕ))).comp
      (hg.meas 0), fun x p => ?_⟩
    rw [show p = (p.1, p.2) from rfl, planV_trySettle_min]
    exact hg.le 0 x (p.1, ⟨min p.2 n, by omega⟩)
  choose g hg h using key
  exact ⟨g, hg, h⟩

end Env

namespace DensityModel

variable {Θ S Z : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] {ν : Measure Θ} {μ : Measure O}
  [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A)

/-- Mean pay of `a` under the belief in memory `z`. -/
noncomputable def meanPay (r : O → ℝ) (z : Z) (a : A) : ℝ := ∫ o, r o * D.pred z a o ∂μ

/-- Highest mean pay under the belief in memory `z`. -/
noncomputable def topPay (r : O → ℝ) (z : Z) : ℝ := ⨆ a, D.meanPay r z a

/-- Expected value of `f` at the memory left after `m` tries of `a`. -/
noncomputable def afterTries (a : A) (f : Z → ℝ) : ℕ → Z → ℝ
  | 0, z => f z
  | m + 1, z => ∫ o, afterTries a f m (D.upd z a o) * D.pred z a o ∂μ

/-- Mean pay of `a` in world `θ`. -/
noncomputable def worldPay (r : O → ℝ) (θ : Θ) (s : S) (a : A) : ℝ := ∫ o, r o * D.lik θ s a o ∂μ

/-- Expected pay per step of someone told the world. -/
noncomputable def toldPay (r : O → ℝ) (z : Z) : ℝ := ∫ θ, D.belief z θ * ⨆ a, D.worldPay r θ (D.phys z) a ∂ν

/-- The value `probe.py` gives a plan, with `J z a k` its number for the expected best mean after `k` tries. -/
noncomputable def tryValue (r : O → ℝ) (γ : ℝ≥0) (J : Z → A → ℕ → ℝ) (n : ℕ) (z : Z) (p : A × ℕ) : ℝ :=
  disc γ (min n (p.2 + 1)) * D.meanPay r z p.1 + γ ^ (p.2 + 1) * disc γ (n - (p.2 + 1)) * J z p.1 (p.2 + 1)

variable {D} {r : O → ℝ} {γ : ℝ≥0} {w : ℕ → Z → ℝ} {z0 : Z} {N : ℕ}

lemma meanPay_eq (z : Z) (a : A) : D.meanPay r z a = ∫ o, r o ∂(D.predK (z, a)) :=
  (integral_densKer D.predU_meas (fun _ _ => D.pred_nonneg _ _ _) (z, a) _).symm

lemma worldPay_eq (θ : Θ) (s : S) (a : A) : D.worldPay r θ s a = ∫ o, r o ∂(D.likK (θ, (s, a))) :=
  (integral_densKer D.likU_meas (fun _ _ => D.lik_nonneg _ _ _ _) (θ, (s, a)) _).symm

lemma afterTries_succ (a : A) (f : Z → ℝ) (m : ℕ) (z : Z) :
    D.afterTries a f (m + 1) z = ∫ o, D.afterTries a f m (D.upd z a o) ∂(D.predK (z, a)) :=
  (integral_densKer D.predU_meas (fun _ _ => D.pred_nonneg _ _ _) (z, a) _).symm

lemma measurable_meanPay (hr : Measurable r) : Measurable fun q : Z × A => D.meanPay r q.1 q.2 := by
  simp only [meanPay_eq]
  exact ((hr.comp measurable_snd).stronglyMeasurable.integral_kernel_prod_right' (κ := D.predK)).measurable

lemma measurable_worldPay (hr : Measurable r) (s : S) (a : A) : Measurable fun θ => D.worldPay r θ s a := by
  simp only [worldPay_eq]
  have h := ((hr.comp measurable_snd).stronglyMeasurable.integral_kernel_prod_right' (κ := D.likK)).measurable
  exact h.comp (f := fun θ => (θ, (s, a))) (measurable_id.prodMk measurable_const)

/-! ### If the physical state never changes, beliefs are fair games -/

section Static

/-- Averaging the belief over the next observation gives the belief back. -/
lemma postK_bind (z : Z) (a : A) : (D.postK.comap (D.upd z a) (D.upd_meas' z a)) ∘ₘ (D.predK (z, a)) = D.postK z := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_bind (Kernel.aemeasurable _) hf.aemeasurable]
  have h := D.bayes_test z a (F := fun q => f q.1) (hf.comp measurable_fst)
  simpa using h.symm

/-- Predictions average the worlds over the belief. -/
lemma likK_bind (z : Z) (a : A) :
    (D.likK.comap (fun θ => (θ, (D.phys z, a))) (measurable_id.prodMk measurable_const)) ∘ₘ (D.postK z) = D.predK (z, a) := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_bind (Kernel.aemeasurable _) hf.aemeasurable]
  have h := D.bayes_test z a (F := fun q => f q.2) (hf.comp measurable_snd)
  simpa using h

/-- Bound on the size of any one step's pay, averaged over the belief. -/
noncomputable def payBound (D : DensityModel ν μ S Z A) (r : O → ℝ) (z : Z) : ℝ≥0∞ :=
  ∫⁻ θ, ⨆ a, ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (D.phys z, a))) ∂(D.postK z)

lemma measurable_absPay (hr : Measurable r) (s : S) (a : A) : Measurable fun θ => ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (s, a))) :=
  (Measurable.lintegral_kernel (κ := D.likK) hr.eNorm).comp (f := fun θ => (θ, (s, a))) (measurable_id.prodMk measurable_const)

lemma absPay_le (hr : Measurable r) (z : Z) (a : A) : ∫⁻ o, ‖r o‖ₑ ∂(D.predK (z, a)) ≤ D.payBound r z := by
  have h := D.bayes_test z a (F := fun q => ‖r q.2‖ₑ) (hr.comp measurable_snd).eNorm
  simp only [lintegral_const, measure_univ, mul_one] at h
  rw [← h]
  exact lintegral_mono fun θ => le_iSup (fun a => ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (D.phys z, a)))) a

lemma integrable_pay (hr : Measurable r) (hw : D.Growth r γ w) (z : Z) (a : A) : Integrable r (D.predK (z, a)) := by
  refine ⟨hr.aestronglyMeasurable, lt_of_le_of_lt ?_ (ENNReal.ofReal_lt_top (r := w 1 z))⟩
  exact (lintegral_mono fun o => le_self_add).trans ((hw.envelope hr).step 0 z a)

variable [Finite A] [Nonempty A]

lemma measurable_bestAbs (hr : Measurable r) (s : S) : Measurable fun θ => ⨆ a, ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (s, a))) :=
  Measurable.iSup fun a => measurable_absPay hr s a

lemma payBound_ne_top (hr : Measurable r) (hw : D.Growth r γ w) (z : Z) : D.payBound r z ≠ ∞ := by
  have := Fintype.ofFinite A
  refine ne_top_of_le_ne_top (b := ∑ a, ∫⁻ o, ‖r o‖ₑ ∂(D.predK (z, a))) (ENNReal.sum_ne_top.2 fun a _ =>
    (integrable_pay hr hw z a).2.ne) ?_
  have h : ∀ a, ∫⁻ o, ‖r o‖ₑ ∂(D.predK (z, a)) = ∫⁻ θ, ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (D.phys z, a))) ∂(D.postK z) := fun a => by
    have h := D.bayes_test z a (F := fun q => ‖r q.2‖ₑ) (hr.comp measurable_snd).eNorm
    simp only [lintegral_const, measure_univ, mul_one] at h
    exact h.symm
  simp only [h]
  rw [← lintegral_finsetSum _ fun a _ => measurable_absPay hr _ a]
  exact lintegral_mono fun θ => iSup_le fun a =>
    Finset.single_le_sum (f := fun a => ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (D.phys z, a)))) (fun _ _ => zero_le) (Finset.mem_univ a)

lemma lintegral_payBound (hr : Measurable r) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) (z : Z) (a : A) :
    ∫⁻ o, D.payBound r (D.upd z a o) ∂(D.predK (z, a)) = D.payBound r z := by
  have h := D.bayes_test z a (F := fun q => ⨆ a, ∫⁻ o, ‖r o‖ₑ ∂(D.likK (q.1, (D.phys z, a))))
    ((measurable_bestAbs hr _).comp measurable_fst)
  simp only [lintegral_const, measure_univ, mul_one] at h
  simp only [payBound, hs]
  exact h.symm

lemma integral_postK_upd {z : Z} (a : A) {f : Θ → ℝ} (hf : Integrable f (D.postK z)) :
    ∫ o, ∫ θ, f θ ∂(D.postK (D.upd z a o)) ∂(D.predK (z, a)) = ∫ θ, f θ ∂(D.postK z) := by
  have h := postK_bind (D := D) z a
  rw [← h] at hf
  have e := integral_mix hf
  rw [h] at e
  exact e.symm

lemma meanPay_eq_world (hr : Measurable r) (hw : D.Growth r γ w) (z : Z) (a : A) :
    Integrable (fun θ => D.worldPay r θ (D.phys z) a) (D.postK z)
      ∧ D.meanPay r z a = ∫ θ, D.worldPay r θ (D.phys z) a ∂(D.postK z) := by
  have hi := integrable_pay hr hw z a
  rw [← likK_bind] at hi
  have e := integral_mix hi
  have i := integrable_mix hi
  rw [likK_bind] at e
  simp only [worldPay_eq, meanPay_eq]
  exact ⟨i, e⟩

/-- The mean pay expected after any try is the mean pay now. -/
theorem meanPay_fair (hr : Measurable r) (hw : D.Growth r γ w) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) (z : Z) (a k : A) :
    ∫ o, D.meanPay r (D.upd z a o) k ∂(D.predK (z, a)) = D.meanPay r z k := by
  rw [(meanPay_eq_world hr hw z k).2, ← integral_postK_upd a (meanPay_eq_world hr hw z k).1]
  refine integral_congr_ae (Filter.Eventually.of_forall fun o => ?_)
  simp only [(meanPay_eq_world hr hw _ k).2, hs]

lemma exists_eq_top (f : A → ℝ) : ∃ a, f a = ⨆ a, f a := exists_eq_ciSup_of_finite

lemma meanPay_le_bound (hr : Measurable r) (z : Z) (a : A) : ‖D.meanPay r z a‖ₑ ≤ D.payBound r z := by
  rw [meanPay_eq]; exact (eNorm_integral_le_lintegral_eNorm _).trans (absPay_le hr z a)

lemma topPay_le_bound (hr : Measurable r) (z : Z) : ‖D.topPay r z‖ₑ ≤ D.payBound r z := by
  obtain ⟨a, ha⟩ := exists_eq_top fun a => D.meanPay r z a
  rw [topPay, ← ha]; exact meanPay_le_bound hr z a

lemma measurable_topPay (hr : Measurable r) : Measurable (D.topPay r) :=
  Measurable.iSup fun _ => (measurable_meanPay hr).comp (measurable_id.prodMk measurable_const)

lemma integrable_upd (hr : Measurable r) (hw : D.Growth r γ w) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) {f : Z → ℝ}
    (hf : Measurable f) (hb : ∀ z, ‖f z‖ₑ ≤ D.payBound r z) (z : Z) (a : A) :
    Integrable (fun o => f (D.upd z a o)) (D.predK (z, a)) :=
  ⟨(hf.comp (D.upd_meas' z a)).aestronglyMeasurable, lt_of_le_of_lt ((lintegral_mono fun _ => hb _).trans_eq
    (lintegral_payBound hr hs z a)) (payBound_ne_top hr hw z).lt_top⟩

lemma afterTries_spec (hr : Measurable r) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) (a : A) {f : Z → ℝ}
    (hf : Measurable f) (hb : ∀ z, ‖f z‖ₑ ≤ D.payBound r z) :
    ∀ m, Measurable (D.afterTries a f m) ∧ ∀ z, ‖D.afterTries a f m z‖ₑ ≤ D.payBound r z
  | 0 => ⟨hf, hb⟩
  | m + 1 => by
    obtain ⟨h1, h2⟩ := afterTries_spec hr hs a hf hb m
    constructor
    · have h : Measurable fun q : (Z × A) × O => D.afterTries a f m (D.upd q.1.1 q.1.2 q.2) := h1.comp D.upd_meas
      have h' := (h.stronglyMeasurable.integral_kernel_prod_right' (κ := D.predK)).measurable
      simpa only [funext (afterTries_succ a f m), Function.comp_def, id] using
        h'.comp (measurable_id.prodMk measurable_const)
    · intro z
      rw [afterTries_succ]
      exact (eNorm_integral_le_lintegral_eNorm _).trans ((lintegral_mono fun _ => h2 _).trans_eq (lintegral_payBound hr hs z a))

lemma integral_look (hr : Measurable r) (hw : D.Growth r γ w) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) {f : Z → ℝ}
    (hf : Measurable f) (hb : ∀ z, ‖f z‖ₑ ≤ D.payBound r z) (z : Z) (a k : A) (u v : ℝ) :
    D.memory.backup r γ (fun z' => u * D.meanPay r z' k + v * f z') z a
      = D.meanPay r z a + γ * (u * D.meanPay r z k + v * ∫ o, f (D.upd z a o) ∂(D.predK (z, a))) := by
  have i0 := integrable_pay hr hw z a
  have i1 := (integrable_upd hr hw hs ((measurable_meanPay hr).comp (measurable_id.prodMk (measurable_const (a := k))))
    (fun z => meanPay_le_bound hr z k) z a).const_mul u
  have i2 := (integrable_upd hr hw hs hf hb z a).const_mul v
  have e := integral_add i0 ((i1.add i2).const_mul (γ : ℝ))
  rw [integral_const_mul] at e
  have e2 := integral_add i1 i2
  rw [integral_const_mul, integral_const_mul] at e2
  simp only [Pi.add_apply] at e e2
  rw [e2] at e
  rw [meanPay_eq z a, ← meanPay_fair hr hw hs z a k]
  exact e

variable {best : Z → A} {hbest : Measurable best}

/-- **The formula in `probe.py` is the true value of the plan.** With `γ = 1`: `m` tries at the mean pay of `a`, then `n - m`
steps at the expected best mean after `m` tries. It needs a world whose physical state stays put. -/
theorem planV_trySettle_eq (hr : Measurable r) (hw : D.Growth r γ w) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z)
    (hmax : ∀ z a, D.meanPay r z a ≤ D.meanPay r z (best z)) : ∀ n z p,
    D.memory.planV r γ (trySettle hbest) n z p = D.tryValue r γ (fun z a k => D.afterTries a (D.topPay r) k z) n z p
  | 0, z, p => by simp [Env.planV, tryValue]
  | n + 1, z, (a, m) => by
    have ea : ∀ m, (trySettle hbest).act (n + 1) (a, m) z = a := fun _ => rfl
    have ht : ∀ z, D.meanPay r z (best z) = D.topPay r z := fun z =>
      le_antisymm (le_ciSup (f := fun a => D.meanPay r z a) (Set.finite_range _).bddAbove _) (ciSup_le (hmax z))
    have IH := planV_trySettle_eq hr hw hs hmax n
    simp only [Env.planV, IH]
    cases m with
    | zero =>
      have h : (fun z' => D.tryValue r γ (fun z a k => D.afterTries a (D.topPay r) k z) n z' ((trySettle hbest).next n (a, 0) z'))
          = fun z' => 0 * D.meanPay r z' a + disc γ n * D.topPay r z' := by
        funext z'
        simp [trySettle, tryValue, ht]
      have e : ∫ o, D.topPay r (D.upd z a o) ∂(D.predK (z, a)) = D.afterTries a (D.topPay r) 1 z :=
        (afterTries_succ (D := D) a (D.topPay r) 0 z).symm
      rw [ea, h, integral_look hr hw hs (measurable_topPay hr) (topPay_le_bound hr), e]
      simp only [tryValue, zero_add, pow_one, Nat.add_sub_cancel]
      rw [show min (n + 1) 1 = 0 + 1 by omega, disc_succ, disc_zero]
      ring
    | succ m =>
      have h : (fun z' => D.tryValue r γ (fun z a k => D.afterTries a (D.topPay r) k z) n z'
            ((trySettle hbest).next n (a, m + 1) z'))
          = fun z' => disc γ (min n (m + 1)) * D.meanPay r z' a
            + (γ ^ (m + 1) * disc γ (n - (m + 1))) * D.afterTries a (D.topPay r) (m + 1) z' := by
        funext z'
        simp [trySettle, tryValue]
      obtain ⟨h1, h2⟩ := afterTries_spec hr hs a (measurable_topPay hr) (topPay_le_bound hr) (m + 1)
      rw [ea, h, integral_look hr hw hs h1 h2, ← afterTries_succ]
      simp only [tryValue]
      rw [show min (n + 1) (m + 1 + 1) = min n (m + 1) + 1 by omega, disc_succ,
        show n + 1 - (m + 1 + 1) = n - (m + 1) by omega, pow_succ' _ (m + 1)]
      ring

/-! ### The told world bounds everyone -/

lemma toldPay_eq (z : Z) : D.toldPay r z = ∫ θ, ⨆ a, D.worldPay r θ (D.phys z) a ∂(D.postK z) :=
  (integral_belief (D := D) z _).symm

lemma measurable_told (hr : Measurable r) (s : S) : Measurable fun θ => ⨆ a, D.worldPay r θ s a :=
  Measurable.iSup fun a => measurable_worldPay hr s a

lemma told_le_bound (θ : Θ) (s : S) : ‖⨆ a, D.worldPay r θ s a‖ₑ ≤ ⨆ a, ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (s, a))) := by
  obtain ⟨a, ha⟩ := exists_eq_top fun a => D.worldPay r θ s a
  rw [← ha, worldPay_eq]
  exact (eNorm_integral_le_lintegral_eNorm _).trans (le_iSup (fun a => ∫⁻ o, ‖r o‖ₑ ∂(D.likK (θ, (s, a)))) a)

lemma integrable_told (hr : Measurable r) (hw : D.Growth r γ w) (z : Z) :
    Integrable (fun θ => ⨆ a, D.worldPay r θ (D.phys z) a) (D.postK z) :=
  ⟨(measurable_told hr _).aestronglyMeasurable, lt_of_le_of_lt (lintegral_mono fun θ => told_le_bound θ _)
    (payBound_ne_top hr hw z).lt_top⟩

lemma toldPay_le_bound (z : Z) : ‖D.toldPay r z‖ₑ ≤ D.payBound r z := by
  rw [toldPay_eq]
  exact (eNorm_integral_le_lintegral_eNorm _).trans (lintegral_mono fun θ => told_le_bound θ _)

lemma meanPay_le_told (hr : Measurable r) (hw : D.Growth r γ w) (z : Z) (a : A) : D.meanPay r z a ≤ D.toldPay r z := by
  rw [(meanPay_eq_world hr hw z a).2, toldPay_eq]
  exact integral_mono (meanPay_eq_world hr hw z a).1 (integrable_told hr hw z) fun θ =>
    le_ciSup (f := fun a => D.worldPay r θ (D.phys z) a) (Set.finite_range _).bddAbove a

/-- Growth bound under which `disc γ n * toldPay` is allowed as a value. -/
lemma told_envelope (hr : Measurable r) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) :
    D.memory.Envelope r γ fun n z => (∑ i ∈ Finset.range n, (γ : ℝ≥0∞) ^ i) * D.payBound r z where
  meas n := by
    have h : Measurable fun q : Z × Θ => ⨆ a, ∫⁻ o, ‖r o‖ₑ ∂(D.likK (q.2, (D.phys q.1, a))) := Measurable.iSup fun a =>
      (Measurable.lintegral_kernel (κ := D.likK) hr.eNorm).comp (f := fun q : Z × Θ => (q.2, (D.phys q.1, a)))
        (measurable_snd.prodMk ((D.phys_meas.comp measurable_fst).prodMk measurable_const))
    exact (h.lintegral_kernel_prod_right' (κ := D.postK)).const_mul _
  step n z a := by
    change ∫⁻ o, (‖r o‖ₑ + γ * ((∑ i ∈ Finset.range n, (γ : ℝ≥0∞) ^ i) * D.payBound r (D.upd z a o))) ∂(D.predK (z, a)) ≤ _
    rw [lintegral_add_left hr.eNorm, lintegral_const_mul' _ _ ENNReal.coe_ne_top,
      lintegral_const_mul' _ _ (ENNReal.sum_ne_top.2 fun _ _ => ENNReal.pow_ne_top ENNReal.coe_ne_top), lintegral_payBound hr hs]
    refine (add_le_add_left (absPay_le hr z a) _).trans_eq ?_
    rw [Finset.sum_range_succ', add_mul, pow_zero, one_mul, add_comm, ← mul_assoc, Finset.mul_sum]
    simp only [pow_succ']

/-- **What the belief itself says is still to be gained.** No policy earns more than being told the world would pay, and any
agent `π'` falls short of the Bayes optimum by at most the pay it gives up per step to someone who is told, averaged over the
beliefs and actions it goes through. Both numbers are read inside the belief. -/
theorem optimum_sub_le_told [MeasurableSingletonClass A] (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w)
    (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z) (z0 : Z) (N : ℕ) (π' : Policy A O) :
    D.V r γ N z0 ≤ disc γ N * D.toldPay r z0 ∧ D.V r γ N z0 - D.bayesReturn r γ z0 N π'
      ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * D.bayesMean z0 π' j (fun z a => D.toldPay r z - D.meanPay r z a) := by
  obtain ⟨g, hg, hopt⟩ := (bayes_optimal hγ hr hw z0 N).2
  have hW := told_envelope (D := D) (γ := γ) hr hs
  have hfin : ∀ n z, (∑ i ∈ Finset.range n, (γ : ℝ≥0∞) ^ i) * D.payBound r z ≠ ∞ := fun n z =>
    ENNReal.mul_ne_top (ENNReal.sum_ne_top.2 fun _ _ => ENNReal.pow_ne_top ENNReal.coe_ne_top) (payBound_ne_top hr hw z)
  have mt : Measurable (D.toldPay r) := by
    have h : Measurable fun q : Z × Θ => ⨆ a, D.worldPay r q.2 (D.phys q.1) a := Measurable.iSup fun a => by
      simp only [worldPay_eq]
      exact ((hr.comp measurable_snd).stronglyMeasurable.integral_kernel_prod_right' (κ := D.likK)).measurable.comp
        (f := fun q : Z × Θ => (q.2, (D.phys q.1, a)))
        (measurable_snd.prodMk ((D.phys_meas.comp measurable_fst).prodMk measurable_const))
    simp only [funext (toldPay_eq (D := D) (r := r))]
    exact (h.stronglyMeasurable.integral_kernel_prod_right' (κ := D.postK)).measurable
  have hb : ∀ n z a, D.memory.backup r γ (fun z => disc γ n * D.toldPay r z) z a
      = D.meanPay r z a + γ * (disc γ n * D.toldPay r z) := by
    intro n z a
    have h := integral_look hr hw hs mt toldPay_le_bound z a a 0 (disc γ n)
    simp only [zero_mul, zero_add] at h
    rw [h, toldPay_eq z, ← integral_postK_upd a (integrable_told hr hw z)]
    congr 3
    refine integral_congr_ae (Filter.Eventually.of_forall fun o => ?_)
    simp only [toldPay_eq, hs]
  have h := Env.ret_le_of_no_improvement (E := D.memory) (x0 := z0) (N := N) (U := fun n z => disc γ n * D.toldPay r z) hW hγ hr
    (hfin N z0) (fun n => mt.const_mul _) (fun n z => ?_) (fun z => by simp) (fun n z a => ?_) (D.play z0 N g hg) π'
  · rw [← bayesReturn_eq hγ hr hw, ← bayesReturn_eq hγ hr hw, hopt] at h
    refine ⟨h.1, h.2.trans_eq (Finset.sum_congr rfl fun j hj => ?_)⟩
    have m : Measurable fun q : Z × A => D.toldPay r q.1 - D.meanPay r q.1 q.2 :=
      (mt.comp measurable_fst).sub (measurable_meanPay hr)
    have e1 : ∀ z, (∑ i ∈ Finset.range 1, (γ : ℝ≥0∞) ^ i) * D.payBound r z = D.payBound r z := by simp
    have i := (hW.integrable_visit (π := π') (k := j) (m := 1) hγ (hfin _ z0) (F := fun z _ => D.toldPay r z)
      (mt.comp measurable_fst) fun z _ => (toldPay_le_bound z).trans_eq (e1 z).symm).sub
      (hW.integrable_visit (π := π') (k := j) (m := 1) hγ (hfin _ z0) (F := fun z a => D.meanPay r z a)
        (measurable_meanPay hr) fun z a => (meanPay_le_bound hr z a).trans_eq (e1 z).symm)
    rw [bayesMean_eq m i]
    congr 2 with q
    rw [hb, disc_succ]
    ring
  · rw [eNorm_mul]
    gcongr
    · rw [Real.eNorm_of_nonneg (disc_nonneg _ _), disc, ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [ENNReal.ofReal_pow (NNReal.coe_nonneg γ), ENNReal.ofReal_coe_nnreal]
    · exact toldPay_le_bound z
  · simp only [hb, disc_succ]
    linarith [meanPay_le_told hr hw z a]

end Static

/-! ### The agent of `probe.py` -/

lemma bayesMean_state {π : Policy A O} {k : ℕ} {f : Z → ℝ} (hf : Measurable f)
    (hi : Integrable (fun h => f (D.memAfter z0 k h)) (D.memory.law z0 π k)) :
    D.bayesMean z0 π k (fun z _ => f z) = ∫ h, f (D.memAfter z0 k h) ∂(D.memory.law z0 π k) := by
  have m : Measurable fun h : Hist A O k => f (D.memAfter z0 k h) := hf.comp (D.memory.measurable_state z0 k)
  have hs := D.memory.measurable_sa (A := A) (O := O) z0 k
  have mf : Measurable fun q : Z × A => f q.1 := hf.comp measurable_fst
  have i : Integrable (fun q : Z × A => f q.1) (D.memory.visit z0 π k) := by
    rw [Env.visit, integrable_map_measure mf.aestronglyMeasurable hs.aemeasurable]
    rw [← D.memory.dec_fst z0 π k, integrable_map_measure m.aestronglyMeasurable measurable_fst.aemeasurable] at hi
    exact hi
  rw [bayesMean_eq (F := fun z _ => f z) mf i, Env.visit, integral_map hs.aemeasurable mf.aestronglyMeasurable,
    D.memory.integral_law_eq z0 π k m]
  rfl

section Any

variable [Finite A] [Nonempty A] [MeasurableSingletonClass A] [Countable P] [MeasurableSingletonClass P]

/-- **Any family, any model.** An agent reads the steps left, its memory and the plan in hand, and picks a plan that its
estimates rate no lower than the plan in hand. If the estimates are within `ε n z` of the truth, its Bayes return is at most
the optimum and at least the value of every plan rated no higher than its first choice, less twice the `ε` it meets. -/
theorem replan_sound_approx (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (F : Plans P Z A) (z0 : Z) (N : ℕ)
    {est : ℕ → Z → P → ℝ} {ε : ℕ → Z → ℝ} (hε : ∀ n z p, |est n z p - D.memory.planV r γ F n z p| ≤ ε n z)
    (mε : ∀ n, Measurable (ε n)) {σ : ℕ → Z → P → P} (hσ : ∀ n, Measurable fun q : Z × P => σ n q.1 q.2)
    (hk : ∀ n z q, est n z q ≤ est n z (σ n z q)) (q0 p : P) (hp : est N z0 p ≤ est N z0 (σ N z0 q0))
    (hi : ∀ j < N, Integrable (fun h => ε (N - j) (D.memAfter z0 j h)) (D.memory.law z0
      (D.memory.follow F z0 N (D.memory.choices F z0 N σ q0) (Env.measurable_choices hσ)) j)) :
    D.memory.planV r γ F N z0 p - 2 * ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * D.bayesMean z0
          (D.memory.follow F z0 N (D.memory.choices F z0 N σ q0) (Env.measurable_choices hσ)) j (fun z _ => ε (N - j) z)
        ≤ D.bayesReturn r γ z0 N (D.memory.follow F z0 N (D.memory.choices F z0 N σ q0) (Env.measurable_choices hσ)) ∧
      D.bayesReturn r γ z0 N (D.memory.follow F z0 N (D.memory.choices F z0 N σ q0) (Env.measurable_choices hσ))
        ≤ D.V r γ N z0 := by
  refine ⟨?_, (bayes_optimal hγ hr hw z0 N).1.2 ⟨_, rfl⟩⟩
  rw [bayesReturn_eq hγ hr hw]
  refine le_trans (le_of_eq ?_) (Env.planV_sub_le_ret (hw.envelope hr) hγ hr ENNReal.ofReal_ne_top (Env.measurable_choices hσ) p
    (e := fun j h => 2 * ε (N - j) (D.memAfter z0 j h)) (fun j hj => (hi j hj).const_mul 2)
    fun j _ => Filter.Eventually.of_forall fun h => ?_)
  · rw [Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [bayesMean_state (mε _) (hi j (Finset.mem_range.1 hj)), integral_const_mul, mul_left_comm]
  · have h3 : est (N - j) (D.memory.state z0 j h) (D.memory.held F z0 N (D.memory.choices F z0 N σ q0) p j h)
        ≤ est (N - j) (D.memory.state z0 j h) (D.memory.choices F z0 N σ q0 j h) := by
      cases j with
      | zero => exact hp
      | succ j => exact hk _ _ _
    have h1 := (abs_le.1 (hε (N - j) (D.memory.state z0 j h) (D.memory.choices F z0 N σ q0 j h))).2
    have h2 := (abs_le.1 (hε (N - j) (D.memory.state z0 j h)
      (D.memory.held F z0 N (D.memory.choices F z0 N σ q0) p j h))).1
    simp only [memAfter]
    linarith

variable {best : Z → A} {hbest : Measurable best}

/-- What `probe.py` compares with `n` steps left and plan `q` in hand: every action for each number of tries in `grid n`, every
action for the tries `q` has left, and settling now. -/
def searched (best : Z → A) (grid : ℕ → Finset ℕ) (n : ℕ) (z : Z) (q : A × ℕ) : Set (A × ℕ) :=
  {p | p.2 ∈ grid n ∨ p = (best z, n) ∨ (p.2 = q.2 ∧ q.2 + 1 < n)}

/-- A measurable rule that picks the best-rated searched plan always exists. -/
theorem exists_search (hbest : Measurable best) (grid : ℕ → Finset ℕ) {est : ℕ → Z → A × ℕ → ℝ}
    (hest : ∀ n p, Measurable fun z => est n z p) :
    ∃ σ : ℕ → Z → A × ℕ → A × ℕ, (∀ n, Measurable fun q : Z × (A × ℕ) => σ n q.1 q.2) ∧
      ∀ n z q, σ n z q ∈ searched best grid n z q ∧ ∀ p ∈ searched best grid n z q, est n z p ≤ est n z (σ n z q) := by
  have key : ∀ n, ∃ s : Z × (A × ℕ) → A × ℕ, Measurable s ∧
      ∀ y, s y ∈ searched best grid n y.1 y.2 ∧ ∀ p ∈ searched best grid n y.1 y.2, est n y.1 p ≤ est n y.1 (s y) := by
    intro n
    let cand : Option (A × Option (grid n)) → Z × (A × ℕ) → A × ℕ := fun i y => match i with
      | none => (best y.1, n)
      | some (a, some g) => (a, g)
      | some (a, none) => if y.2.2 + 1 < n then (a, y.2.2) else (best y.1, n)
    let _ : MeasurableSpace (Option (A × Option (grid n))) := ⊤
    have mc : ∀ i, Measurable (cand i) := by
      have h0 : Measurable fun y : Z × (A × ℕ) => (best y.1, n) := (hbest.comp measurable_fst).prodMk measurable_const
      rintro (_ | ⟨a, _ | g⟩)
      · exact h0
      · exact Measurable.ite (measurableSet_lt (measurable_snd.snd.add_const 1) measurable_const)
          (measurable_const.prodMk measurable_snd.snd) h0
      · exact measurable_const
    have me : Measurable fun q : Z × (A × ℕ) => est n q.1 q.2 := measurable_from_prod_countable_left (hest n)
    have hc : ∀ i y, cand i y ∈ searched best grid n y.1 y.2 := by
      rintro (_ | ⟨a, _ | k⟩) y
      · exact Or.inr (Or.inl rfl)
      · by_cases h : y.2.2 + 1 < n
        · simp only [cand, h, ite_true]; exact Or.inr (Or.inr ⟨rfl, h⟩)
        · simp only [cand, h, ite_false]; exact Or.inr (Or.inl rfl)
      · exact Or.inl k.2
    obtain ⟨g, hg⟩ := exists_greedy (Q := fun _ (y : Z × (A × ℕ)) i => est n y.1 (cand i y)) fun _ i =>
      me.comp (measurable_fst.prodMk (mc i))
    have mu : Measurable fun q : (Z × (A × ℕ)) × Option (A × Option (grid n)) => cand q.2 q.1 :=
      measurable_from_prod_countable_left mc
    refine ⟨fun y => cand (g 0 y) y, mu.comp (measurable_id.prodMk (hg.meas 0)), fun y => ⟨hc _ y, ?_⟩⟩
    rintro ⟨a, m⟩ (h | h | ⟨h, h'⟩)
    · exact hg.le 0 y (some (a, some ⟨m, h⟩))
    · rw [h]; exact hg.le 0 y none
    · have e : cand (some (a, none)) y = (a, m) := by
        dsimp only at h
        simp only [cand, h', ite_true, h]
      rw [← e]; exact hg.le 0 y (some (a, none))
  choose s hs h using key
  exact ⟨fun n z q => s n (z, q), hs, fun n z q => h n (z, q)⟩

/-- **The agent of `probe.py`, on an exact belief.** `J z a k` is its number for the expected best mean after `k` tries, wrong
by at most `η`; nothing else in its formula is approximate. It rates only the searched plans, a set that changes with the steps
left and the plan in hand. Then its Bayes return is
* at least the true value of every plan searched at the first step, less twice the error of `J` where the agent goes, weighted
  by the steps left after this one (the last step costs nothing);
* at most the Bayes optimum, and short of it by at most the pay given up to someone who is told the world, on its own path. -/
theorem probe_plan_sound (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (hs : ∀ z a o, D.phys (D.upd z a o) = D.phys z)
    (hmax : ∀ z a, D.meanPay r z a ≤ D.meanPay r z (best z)) (z0 : Z) (N : ℕ) (grid : ℕ → Finset ℕ) {J : Z → A → ℕ → ℝ}
    {η : ℕ → Z → ℝ} (mη : ∀ n, Measurable (η n))
    (hη : ∀ n z a k, 1 ≤ k → k < n → |J z a k - D.afterTries a (D.topPay r) k z| ≤ η n z)
    {σ : ℕ → Z → A × ℕ → A × ℕ} (hσ : ∀ n, Measurable fun q : Z × (A × ℕ) => σ n q.1 q.2)
    (hsearch : ∀ n z q, ∀ p ∈ searched best grid n z q, D.tryValue r γ J n z p ≤ D.tryValue r γ J n z (σ n z q)) (q0 : A × ℕ)
    (hi : ∀ j < N, Integrable (fun h => η (N - j) (D.memAfter z0 j h)) (D.memory.law z0 (D.memory.follow (trySettle hbest) z0 N
      (D.memory.choices (trySettle hbest) z0 N σ q0) (Env.measurable_choices hσ)) j)) :
    let π := D.memory.follow (trySettle hbest) z0 N (D.memory.choices (trySettle hbest) z0 N σ q0) (Env.measurable_choices hσ)
    (∀ p ∈ searched best grid N z0 q0, D.tryValue r γ (fun z a k => D.afterTries a (D.topPay r) k z) N z0 p
        - 2 * ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * D.bayesMean z0 π j (fun z _ => γ * disc γ (N - j - 1) * η (N - j) z)
          ≤ D.bayesReturn r γ z0 N π) ∧
      D.bayesReturn r γ z0 N π ≤ D.V r γ N z0 ∧
      D.V r γ N z0 - D.bayesReturn r γ z0 N π
        ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j * D.bayesMean z0 π j (fun z a => D.toldPay r z - D.meanPay r z a) := by
  intro π
  have hV := planV_trySettle_eq (hbest := hbest) hr hw hs hmax
  have hε : ∀ n z p, |D.tryValue r γ J n z p - D.memory.planV r γ (trySettle hbest) n z p| ≤ γ * disc γ (n - 1) * η n z := by
    intro n z p
    rw [hV, tryValue, tryValue, add_sub_add_left_eq_sub, ← mul_sub, abs_mul,
      abs_of_nonneg (mul_nonneg (by positivity) (disc_nonneg _ _))]
    by_cases h : p.2 + 1 < n
    · have h1 := hη n z p.1 (p.2 + 1) (by omega) h
      have h2 := pow_mul_disc_le γ (n - 1) p.2
      have e : n - (p.2 + 1) = n - 1 - p.2 := by omega
      rw [e, pow_succ', mul_assoc (γ : ℝ)]
      exact mul_le_mul (mul_le_mul_of_nonneg_left h2 γ.2) h1 (abs_nonneg _) (mul_nonneg γ.2 (disc_nonneg _ _))
    · rw [show n - (p.2 + 1) = 0 by omega, disc_zero, mul_zero, zero_mul]
      rcases Nat.lt_or_ge 1 n with hn | hn
      · exact mul_nonneg (mul_nonneg γ.2 (disc_nonneg _ _))
          ((abs_nonneg _).trans (hη n z (Classical.arbitrary A) 1 le_rfl hn))
      · rw [show n - 1 = 0 by omega, disc_zero, mul_zero, zero_mul]
  have hk : ∀ n z q, D.tryValue r γ J n z q ≤ D.tryValue r γ J n z (σ n z q) := by
    intro n z q
    by_cases h : q.2 + 1 < n
    · exact hsearch n z q q (Or.inr (Or.inr ⟨rfl, h⟩))
    · refine le_trans ?_ (hsearch n z q (best z, n) (Or.inr (Or.inl rfl)))
      have h1 : min n (q.2 + 1) = n := by omega
      have h2 : n - (q.2 + 1) = 0 := by omega
      simp only [tryValue, h1, h2, min_eq_left (Nat.le_succ n), Nat.sub_eq_zero_of_le (Nat.le_succ n), disc_zero, mul_zero,
        zero_mul, add_zero]
      exact mul_le_mul_of_nonneg_left (hmax z q.1) (disc_nonneg _ _)
  have h := fun p hp => replan_sound_approx hγ hr hw (trySettle hbest) z0 N hε (fun n => (mη n).const_mul _) hσ hk q0 p hp
    fun j hj => (hi j hj).const_mul _
  refine ⟨fun p hp => ?_, (h _ le_rfl).2, (optimum_sub_le_told hγ hr hw hs z0 N π).2⟩
  rw [← hV N z0 p]
  exact (h p (hsearch N z0 q0 p hp)).1

end Any

end DensityModel

end Bamdp

#print axioms Bamdp.Env.ret_follow_eq
#print axioms Bamdp.Env.planV_sub_le_ret
#print axioms Bamdp.Env.planV_le_ret_of_keeps
#print axioms Bamdp.Env.planV_sub_le_ret_of_est
#print axioms Bamdp.Env.planV_sub_two_eps_le_ret_replan
#print axioms Bamdp.Env.two_eps_sharp
#print axioms Bamdp.Env.ret_sub_ret_follow_eq
#print axioms Bamdp.Env.ret_sub_ret_follow_le
#print axioms Bamdp.Env.ret_le_of_no_improvement
#print axioms Bamdp.Env.own_path_not_enough
#print axioms Bamdp.Env.exists_greedy_trySettle
#print axioms Bamdp.DensityModel.planV_trySettle_eq
#print axioms Bamdp.DensityModel.optimum_sub_le_told
#print axioms Bamdp.DensityModel.replan_sound_approx
#print axioms Bamdp.DensityModel.exists_search
#print axioms Bamdp.DensityModel.probe_plan_sound
