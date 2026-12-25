import BamdpRatio

/-!
# A rule within `|A|` of the Bayes optimum, whatever the prior and the number of steps

Loss is measured against knowing the world: `N * best - return`. At every step the rule draws behaviour `a` with a chance proportional to
`1 / (predicted loss of a)`, so that every behaviour carries the same share of the step's expected loss. It reads only the memory: no counts, no number of
steps left. `share_ratio_card`: for every Gaussian prior on the pay weights, noise level, feature map and `N`, it loses at most `|A|` times what the best
policy of all loses.

Proof. Fix any competitor and let both read the same tape of outcomes. While the rule's counts add up to less than `N`, there is a behaviour `b` that
the competitor tries more often than the rule has so far, and the outcomes the rule has seen settle which (`Run.exceeds`). The rule spends the same
expected loss on `b` as on each other behaviour, so the step costs at most `|A|` times what it spends on `b`. A try of `b` made while the rule is
behind on `b` is one the competitor makes too. So these tries add up to at most the competitor's loss.

`rivals_share`: with the closed form `rivals` for the predicted loss the factor is `|A| (|A| - 1)`, which is 2 for two behaviours.
`lookahead_ratio`: an agent without draws has the same bound. It takes the largest pay plus value of the drawing rule afterwards, so unlike the
drawing rule it needs the number of steps left and that value, a nested average over all of them.

Assumed: finitely many behaviours with the same features in every state, so the state never affects pay; a positive definite prior covariance, shared by
the outcome coordinates, which are otherwise independent, so behaviours tell about each other through their noisy pay; known noise variance; no discount.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ}

/-! ### The competitor's lead -/

/-- What outcomes within the counts `c` decide, as events of tapes. -/
@[instance_reducible] def seen (A m : Type*) [Fintype A] [Fintype m] (N : ℕ) (c : A → ℕ) : MeasurableSpace (A × Fin N → m → ℝ) :=
  MeasurableSpace.comap (restr c) inferInstance

lemma seen_mono : Monotone (seen A m N) := by
  rintro c d h _ ⟨D, mD, rfl⟩
  refine ⟨restr c ⁻¹' D, restr_meas c mD, ?_⟩
  ext y; simp only [Set.mem_preimage, restr_restr h]

lemma seen_le (c : A → ℕ) : seen A m N c ≤ (inferInstance : MeasurableSpace (A × Fin N → m → ℝ)) := by
  rintro _ ⟨D, mD, rfl⟩
  exact restr_meas c mD

section Tape
variable {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P]

/-- Following a plan, as a function of the tape alone. -/
noncomputable def onTape (G : Setup S A k m) (F : Plans P (Mem S k m) A) (N : ℕ) (z : Mem S k m) (p : P) : Run (seen A m N) N where
  cnt t y := (walk G F N (z, p, 0) y t).2.2
  act t y := did G F N (z, p, 0) y t
  start _ := rfl
  step _ _ := rfl
  adapted t _ c a := by
    refine ⟨{y | (walk G F N (z, p, 0) y t).2.2 = c ∧ did G F N (z, p, 0) y t = a}, ?_, ?_⟩
    · exact ((walk_meas N _ t).snd.snd (measurableSet_singleton c)).inter (did_meas N _ t (measurableSet_singleton a))
    · ext y
      simp only [Set.mem_preimage, Set.mem_setOf_eq, did]
      constructor
      · rintro ⟨h1, h2⟩
        have h := walk_restr (G := G) (F := F) N (z, p, 0) c y t (Or.inr h1)
        rw [h]; exact ⟨h1, h2⟩
      · rintro ⟨h1, h2⟩
        have h := walk_restr (G := G) (F := F) N (z, p, 0) c y t (Or.inl h1)
        rw [← h]; exact ⟨h1, h2⟩

end Tape

open Classical in
/-- Some member of a set, if there is one. -/
noncomputable def pick (s : A → Prop) : A := if h : ∃ a, s a then h.choose else Classical.arbitrary A

lemma pick_spec {s : A → Prop} (h : ∃ a, s a) : s (pick s) := by rw [pick, dif_pos h]; exact h.choose_spec

/-- A behaviour that the run `O` tries more than `c` times, as far as outcomes within `c` show. -/
noncomputable def lead (O : Run (seen A m N) N) (c : A → ℕ) (y : A × Fin N → m → ℝ) : A := pick fun a => y ∈ O.beyond c a

lemma lead_lt (O : Run (seen A m N) N) {c : A → ℕ} (hc : ∑ a, c a < N) (y : A × Fin N → m → ℝ) : c (lead O c y) < O.cnt N y (lead O c y) := by
  have h : y ∈ O.beyond c (lead O c y) := pick_spec (s := fun a => y ∈ O.beyond c a) (O.exceeds hc y)
  obtain ⟨j, hj, -, h2, h3⟩ := h
  have h4 := O.cnt_mono y (lead O c y) (Nat.succ_le_of_lt hj)
  simp only [O.step, Pi.add_apply, h2, Nat.succ_eq_add_one] at h4
  rw [← h3, Pi.single_eq_same, h3] at h4
  omega

/-- A guess of the leading behaviour for each count, made from outcomes within that count and beyond `d`. -/
structure Advice (d : A → ℕ) (b : (A → ℕ) → (A × Fin N → m → ℝ) → A) : Prop where
  meas : ∀ c, Measurable (b c)
  within : ∀ c y y', (∀ i, d i.1 ≤ i.2 → (i.2 : ℕ) < c i.1 → y i = y' i) → b c y = b c y'

lemma lead_advice (O : Run (seen A m N) N) : Advice 0 (lead O) where
  meas c := by
    have h : Measurable fun y => fun a => y ∈ O.beyond c a :=
      measurable_pi_iff.2 fun a => (seen_le c _ (O.beyond_meas seen_mono c a)).mem
    exact (measurable_of_countable (pick (A := A))).comp h
  within c y y' h := by
    have e : restr c y = restr c y' := by
      funext i
      by_cases hi : (i.2 : ℕ) < c i.1
      · simp only [restr, hi, if_true]; exact h i (Nat.zero_le _) hi
      · simp [restr, hi]
    refine congrArg pick (funext fun a => propext ?_)
    obtain ⟨D, -, hD⟩ := O.beyond_meas seen_mono c a
    rw [← hD, Set.mem_preimage, Set.mem_preimage, e]

/-! ### Loss of the rule on the leading behaviour -/

/-- Expected loss, over the rule's own draws, of tries of the behaviour that `b` names at that moment. The world and the tape are fixed. -/
noncomputable def credit (G : Setup S A k m) (p : Mem S k m → A → ℝ) (x : A → k → ℝ) (j0 : m) (b : (A → ℕ) → (A × Fin N → m → ℝ) → A) :
    ℕ → Mem S k m → (A → ℕ) → (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞
  | 0, _, _, _, _ => 0
  | n + 1, z, c, W, Y => ∑ a, ENNReal.ofReal (p z a) * ((if b c Y = a then short x j0 a W else 0) +
      credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y)

/-- Chances: nonnegative, they sum to 1. -/
structure Chances (p : Mem S k m → A → ℝ) : Prop where
  meas : ∀ a, Measurable fun z => p z a
  nonneg : ∀ z a, 0 ≤ p z a
  sum : ∀ z, ∑ a, p z a = 1

variable {p : Mem S k m → A → ℝ}

lemma Chances.sum' (hp : Chances p) (z : Mem S k m) : ∑ a, ENNReal.ofReal (p z a) = 1 := by
  rw [← ENNReal.ofReal_sum_of_nonneg fun a _ => hp.nonneg z a, hp.sum, ENNReal.ofReal_one]

/-- Tries counted by `credit` are tries the other run makes as well. -/
lemma credit_le (hp : Chances p) {b : (A → ℕ) → (A × Fin N → m → ℝ) → A} {T : A → ℕ} {Y : A × Fin N → m → ℝ}
    (hb : ∀ c, ∑ a, c a < N → c (b c Y) < T (b c Y)) (W : m → k → ℝ) :
    ∀ n (z : Mem S k m) (c : A → ℕ), ∑ a, c a + n ≤ N → credit G p x j0 b n z c W Y ≤ ∑ a, ((T a - c a : ℕ) : ℝ≥0∞) * short x j0 a W := by
  intro n
  induction n with
  | zero => intro z c _; exact zero_le
  | succ n ih =>
    intro z c hc
    have key : ∀ a, (if b c Y = a then short x j0 a W else 0) + credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y ≤
        ∑ a, ((T a - c a : ℕ) : ℝ≥0∞) * short x j0 a W := by
      intro a
      have h1 := ih ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) (by simp only [Pi.add_apply, Finset.sum_add_distrib]; simp; omega)
      refine (add_le_add_right h1 _).trans ?_
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), ← Finset.add_sum_erase _ (fun a => ((T a - c a : ℕ) : ℝ≥0∞) * short x j0 a W) (Finset.mem_univ a), ← add_assoc]
      refine add_le_add ?_ (Finset.sum_le_sum fun a' h => ?_)
      · simp only [Pi.add_apply, Pi.single_eq_same]
        split_ifs with h
        · have h2 := hb c (by omega)
          rw [h] at h2
          have h3 : T a - c a = (T a - (c a + 1)) + 1 := by omega
          rw [h3, Nat.cast_add, Nat.cast_one, add_mul, one_mul, add_comm]
        · rw [zero_add]
          exact mul_le_mul_left (by exact_mod_cast Nat.sub_le_sub_left (Nat.le_succ _) _) _
      · rw [Pi.add_apply, Pi.single_eq_of_ne (Finset.ne_of_mem_erase h), add_zero]
    calc _ ≤ ∑ a, ENNReal.ofReal (p z a) * ∑ a, ((T a - c a : ℕ) : ℝ≥0∞) * short x j0 a W := Finset.sum_le_sum fun a _ => mul_le_mul_right (key a) _
      _ = _ := by rw [← Finset.sum_mul, hp.sum', one_mul]

lemma credit_meas (hp : Chances p) {b : (A → ℕ) → (A × Fin N → m → ℝ) → A} (hb : ∀ c, Measurable (b c)) :
    ∀ n, Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => credit G p x j0 b n q.1.1 q.1.2 q.2.1 q.2.2 := by
  intro n
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    simp only [credit]
    refine Finset.measurable_sum _ fun a _ => ?_
    have h1 : Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => p q.1.1 a := (hp.meas a).comp measurable_fst.fst
    have h2 : Measurable fun q : (A → ℕ) × (A × Fin N → m → ℝ) => b q.1 q.2 := measurable_from_prod_countable_right hb
    have h3 : Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => b q.1.2 q.2.2 :=
      h2.comp (measurable_fst.snd.prodMk measurable_snd.snd)
    have h4 : Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => short x j0 a q.2.1 := (short_meas a).comp measurable_snd.fst
    have h5 : Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => rd q.2.2 a (q.1.2 a) := by
      have h := rd_meas.comp (measurable_snd.snd.prodMk (measurable_const.prodMk ((measurable_pi_apply a).comp measurable_fst.snd)) :
        Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => (q.2.2, (a, q.1.2 a)))
      exact h
    have h6 : Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => (model G).upd q.1.1 a (rd q.2.2 a (q.1.2 a)) := by
      have h := (model G).upd_meas.comp ((measurable_fst.fst.prodMk measurable_const).prodMk h5 :
        Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => ((q.1.1, a), rd q.2.2 a (q.1.2 a)))
      exact h
    have h7 : Measurable fun q : (Mem S k m × (A → ℕ)) × ((m → k → ℝ) × (A × Fin N → m → ℝ)) => q.1.2 + Pi.single a 1 :=
      (measurable_of_countable fun c : A → ℕ => c + Pi.single a 1).comp measurable_fst.snd
    have h8 := ih.comp ((h6.prodMk h7).prodMk measurable_snd)
    exact h1.ennreal_ofReal.mul ((Measurable.ite (h3 (measurableSet_singleton a)) h4 measurable_const).add h8)

lemma credit_put {b : (A → ℕ) → (A × Fin N → m → ℝ) → A} (j : A × Fin N) (o : m → ℝ) (W : m → k → ℝ) (Y : A × Fin N → m → ℝ) :
    ∀ n (z : Mem S k m) (c : A → ℕ), (j.2 : ℕ) < c j.1 →
      credit G p x j0 b n z c W (Function.update Y j o) = credit G p x j0 (fun c Y => b c (Function.update Y j o)) n z c W Y := by
  intro n
  induction n with
  | zero => intro z c _; rfl
  | succ n ih =>
    intro z c hc
    simp only [credit]
    refine Finset.sum_congr rfl fun a _ => ?_
    have e : rd (Function.update Y j o) a (c a) = rd Y a (c a) := by
      unfold rd
      split_ifs with h
      · refine Function.update_of_ne (fun e => ?_) _ _
        subst e; exact lt_irrefl _ hc
      · rfl
    rw [e, ih _ _ (hc.trans_le (by simp))]

lemma advice_put {d : A → ℕ} {b : (A → ℕ) → (A × Fin N → m → ℝ) → A} (h : Advice d b) (a : A) (hd : d a < N) (o : m → ℝ) :
    Advice (d + Pi.single a 1) fun c Y => b c (Function.update Y (a, ⟨d a, hd⟩) o) where
  meas c := (h.meas c).comp (put_meas' _ o)
  within c y y' hy := by
    refine h.within c _ _ fun i h1 h2 => ?_
    by_cases hi : i = (a, ⟨d a, hd⟩)
    · subst hi; simp
    · rw [Function.update_of_ne hi, Function.update_of_ne hi]
      refine hy i ?_ h2
      simp only [Pi.add_apply, Pi.single_apply]
      split_ifs with h3
      · rcases Nat.lt_or_ge (d i.1) i.2 with h4 | h4
        · omega
        · refine absurd (Prod.ext h3 (Fin.ext ?_)) hi
          have : d i.1 = i.2 := le_antisymm h1 h4
          rw [← this, h3]
      · omega

/-! ### Value of the rule -/

/-- Expected return of drawing behaviour `a` with chance `p z a` at every step. -/
noncomputable def mixV (G : Setup S A k m) (p : Mem S k m → A → ℝ) (j0 : m) : ℕ → Mem S k m → ℝ
  | 0, _ => 0
  | n + 1, z => ∑ a, p z a * (model G).look (fun y => y j0) 1 (mixV G p j0 n) z a

section Value
variable (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)

include hx in
/-- Bookkeeping of one step, for any value `V` that does not grow too fast. -/
lemma value_step {w : ℕ → Mem S k m → ℝ} (hw : (model G).Growth (fun y => y j0) 1 w) {n : ℕ} {V : Mem S k m → ℝ} (mV : Measurable V)
    (bV : ∀ z, |V z| ≤ w n z) (z : Mem S k m) (a : A) :
    Integrable (fun y : m → ℝ => (n * best x j0 ((model G).upd z a y) - V ((model G).upd z a y)) * (model G).pred z a y) ∧
      ∫ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - V ((model G).upd z a y)) * (model G).pred z a y =
        n * best x j0 z + paid x j0 z a - (model G).look (fun y => y j0) 1 V z a := by
  have hm := mean_step (j0 := j0) hx z a n 0
  have hl := look_integrable hw mV bV z a
  have e2 : ∀ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - V ((model G).upd z a y)) * (model G).pred z a y =
      (y j0 + (n * best x j0 ((model G).upd z a y) - 0)) * (model G).pred z a y - (y j0 + (1 : ℝ≥0) * V ((model G).upd z a y)) * (model G).pred z a y := by
    intro y; push_cast; ring
  refine ⟨(hm.1.sub hl).congr (Filter.Eventually.of_forall fun y => (e2 y).symm), ?_⟩
  simp only [e2]
  rw [integral_sub hm.1 hl, hm.2, DensityModel.look]; ring

lemma mixV_meas (hp : Chances p) : ∀ n, Measurable (mixV G p j0 n)
  | 0 => measurable_const
  | n + 1 => by
    have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
    refine Finset.measurable_sum _ fun a _ => (hp.meas a).mul ?_
    have h := (Env.measurable_backup (E := (model G).memory) (γ := 1) hr (mixV_meas hp n)).comp (measurable_id.prodMk measurable_const : Measurable fun z => (z, a))
    simpa only [Function.comp_def, DensityModel.look_eq, id] using h

include hB hB0 in
lemma mixV_env (hp : Chances p) : ∀ n z, |mixV G p j0 n z| ≤ coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  intro n
  induction n with
  | zero => intro z; simpa [mixV] using hw.nonneg 0 z
  | succ n ih =>
    intro z
    have h : ∀ a, |(model G).look (fun y => y j0) 1 (mixV G p j0 n) z a| ≤ coef 1 (rate G B 1) (Fintype.card m) 0 (n + 1) * size 1 z := fun a => by
      rw [← DensityModel.look_eq]
      exact abs_le_of_env (hw.nonneg (n + 1) z) ((hw.envelope hr).backup_le (fun z => by
        rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (ih z)) z a)
    calc |mixV G p j0 (n + 1) z| ≤ ∑ a, |p z a * (model G).look (fun y => y j0) 1 (mixV G p j0 n) z a| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a, p z a * (coef 1 (rate G B 1) (Fintype.card m) 0 (n + 1) * size 1 z) := Finset.sum_le_sum fun a _ => by
          rw [abs_mul, abs_of_nonneg (hp.nonneg z a)]; exact mul_le_mul_of_nonneg_left (h a) (hp.nonneg z a)
      _ = _ := by rw [← Finset.sum_mul, hp.sum, one_mul]

include hx hB hB0

/-- The rule's loss, one step at a time. -/
lemma mix_step (hp : Chances p) (n : ℕ) (z : Mem S k m) :
    (n + 1 : ℕ) * best x j0 z - mixV G p j0 (n + 1) z = ∑ a, p z a * ((best x j0 z - paid x j0 z a) +
      ∫ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - mixV G p j0 n ((model G).upd z a y)) * (model G).pred z a y) := by
  have h : ∀ a, p z a * ((best x j0 z - paid x j0 z a) + ∫ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - mixV G p j0 n ((model G).upd z a y)) *
      (model G).pred z a y) = p z a * ((n + 1 : ℕ) * best x j0 z) - p z a * (model G).look (fun y => y j0) 1 (mixV G p j0 n) z a := fun a => by
    rw [(value_step hx (pay_growth (j0 := j0) hB hB0) (mixV_meas hp n) (mixV_env hB hB0 hp n) z a).2]; push_cast; ring
  rw [Finset.sum_congr rfl fun a _ => h a, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.sum, one_mul, mixV]

lemma mixV_le_best (hp : Chances p) (n : ℕ) : ∀ z : Mem S k m, mixV G p j0 n z ≤ n * best x j0 z := by
  induction n with
  | zero => intro z; simp [mixV]
  | succ n ih =>
    intro z
    rw [← sub_nonneg, mix_step hx hB hB0 hp]
    exact Finset.sum_nonneg fun a _ => mul_nonneg (hp.nonneg z a) (add_nonneg (sub_nonneg.2 (paid_le_best x j0 z a))
      (integral_nonneg fun y => mul_nonneg (sub_nonneg.2 (ih _)) ((model G).pred_nonneg _ _ _)))

end Value

/-- The step's expected loss is at most `ρ` times the part spent on any one behaviour. -/
def Shares (x : A → k → ℝ) (j0 : m) (ρ : ℝ) (p : Mem S k m → A → ℝ) : Prop :=
  ∀ z b, ∑ a, p z a * (best x j0 z - paid x j0 z a) ≤ ρ * (p z b * (best x j0 z - paid x j0 z b))

lemma mean_mul_left (z : Mem S k m) {r : ℝ≥0∞} (hr : r ≠ ∞) (f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞) :
    mean G x N z (fun W Y => r * f W Y) = r * mean G x N z f := by
  simp only [mean]
  rw [← lintegral_const_mul' _ _ hr]
  refine lintegral_congr fun W => ?_
  rw [lintegral_const_mul' _ _ hr, mul_left_comm]

lemma mean_sum (z : Mem S k m) (s : Finset A) {f : A → (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞}
    (hf : ∀ a, Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => f a q.1 q.2) :
    mean G x N z (fun W Y => ∑ a ∈ s, f a W Y) = ∑ a ∈ s, mean G x N z (f a) := by
  induction s using Finset.induction_on with
  | empty => simp [mean]
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    rw [← ih]; exact mean_add z (hf a)

lemma credit_at_meas (hp : Chances p) {b : (A → ℕ) → (A × Fin N → m → ℝ) → A} (hb : ∀ c, Measurable (b c)) (n : ℕ) (z : Mem S k m) (c : A → ℕ) :
    Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => credit G p x j0 b n z c q.1 q.2 := by
  have h := (credit_meas (G := G) (x := x) (j0 := j0) hp hb n).comp (measurable_const.prodMk measurable_id :
    Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => ((z, c), q))
  exact h

/-- One term of `credit`, with the next outcome of `a` drawn first. -/
lemma credit_first (hx : ∀ s a, G.φ s a = x a) (hp : Chances p) {b : (A → ℕ) → (A × Fin N → m → ℝ) → A} (hb : ∀ c, Measurable (b c)) (n : ℕ)
    (z : Mem S k m) (c : A → ℕ) (a : A) (ha : c a < N) :
    mean G x N z (fun W Y => credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y) =
      ∫⁻ o, ENNReal.ofReal ((model G).pred z a o) * mean G x N ((model G).upd z a o)
        (credit G p x j0 (fun c' Y => b c' (Function.update Y (a, ⟨c a, ha⟩) o)) n ((model G).upd z a o) (c + Pi.single a 1)) := by
  have h1 : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => rd q.2 a (c a) := by
    have h := rd_meas.comp (measurable_snd.prodMk measurable_const : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => (q.2, (a, c a)))
    exact h
  have h2 : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => (model G).upd z a (rd q.2 a (c a)) := by
    have h := ((model G).upd_meas' z a).comp h1
    exact h
  have mf : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) =>
      credit G p x j0 b n ((model G).upd z a (rd q.2 a (c a))) (c + Pi.single a 1) q.1 q.2 := by
    have h := (credit_meas (G := G) (x := x) (j0 := j0) hp hb n).comp ((h2.prodMk measurable_const).prodMk measurable_id :
      Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => (((model G).upd z a (rd q.2 a (c a)), c + Pi.single a 1), q))
    exact h
  rw [mean_first hx z (a, ⟨c a, ha⟩) mf]
  refine lintegral_congr fun o => congrArg _ (congrArg _ ?_)
  funext W Y
  have e : rd (Function.update Y (a, ⟨c a, ha⟩) o) a (c a) = o := by simp [rd, ha]
  rw [e, credit_put (a, ⟨c a, ha⟩) o W Y n _ _ (by simp)]

/-- **The rule loses at most `ρ` times what it loses on the leading behaviour**, whichever behaviour is named as leading. -/
theorem mix_le_credit (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hp : Chances p) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hS : Shares x j0 ρ p) (n : ℕ) : ∀ (z : Mem S k m) (c : A → ℕ) (b : (A → ℕ) → (A × Fin N → m → ℝ) → A), Advice c b → (∀ a, c a + n ≤ N) →
      ENNReal.ofReal (n * best x j0 z - mixV G p j0 n z) ≤ ENNReal.ofReal ρ * mean G x N z (credit G p x j0 b n z c) := by
  induction n with
  | zero => intro z c b _ _; simp [mixV]
  | succ n ih =>
    intro z c b hb hc
    have ha : ∀ a, c a < N := fun a => by have := hc a; omega
    set I : A → ℝ := fun a => ∫ y : m → ℝ, (n * best x j0 ((model G).upd z a y) - mixV G p j0 n ((model G).upd z a y)) * (model G).pred z a y with hI
    set C : A → ℝ≥0∞ := fun a => mean G x N z fun W Y => credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y with hC
    have hpos : ∀ a (y : m → ℝ), 0 ≤ (n * best x j0 ((model G).upd z a y) - mixV G p j0 n ((model G).upd z a y)) * (model G).pred z a y := fun a y =>
      mul_nonneg (sub_nonneg.2 (mixV_le_best hx hB hB0 hp n _)) ((model G).pred_nonneg _ _ _)
    have hI0 : ∀ a, 0 ≤ I a := fun a => integral_nonneg (hpos a)
    have hg0 : ∀ a, 0 ≤ best x j0 z - paid x j0 z a := fun a => sub_nonneg.2 (paid_le_best x j0 z a)
    -- the rest of the run
    have h1 : ∀ a, ENNReal.ofReal (I a) ≤ ENNReal.ofReal ρ * C a := by
      intro a
      have hst := value_step hx (pay_growth (j0 := j0) hB hB0) (mixV_meas (G := G) (j0 := j0) hp n) (mixV_env hB hB0 hp n) z a
      rw [hC, hI]
      dsimp only
      rw [credit_first hx hp hb.meas n z c a (ha a), ofReal_integral_eq_lintegral_ofReal hst.1 (Filter.Eventually.of_forall (hpos a)),
        ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
      refine lintegral_mono fun o => ?_
      dsimp only
      rw [mul_comm (_ - _), ENNReal.ofReal_mul ((model G).pred_nonneg _ _ _), mul_left_comm]
      refine mul_le_mul_right (ih _ _ _ (advice_put hb a (ha a) o) fun a' => ?_) _
      have := hc a'
      simp only [Pi.add_apply, Pi.single_apply]
      split_ifs <;> omega
    -- the leading behaviour is known now
    obtain ⟨b0, hb0⟩ : ∃ b0, ∀ Y, b c Y = b0 := ⟨b c 0, fun Y => hb.within c _ _ fun i h2 h3 => absurd h3 (not_lt.2 h2)⟩
    have ms : ∀ a, Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => if b0 = a then short x j0 a q.1 else 0 := fun a => by
      split_ifs
      · exact (short_meas a).comp measurable_fst
      · exact measurable_const
    have e1 : credit G p x j0 b (n + 1) z c = fun W Y => ∑ a, ENNReal.ofReal (p z a) * ((if b0 = a then short x j0 a W else 0) +
        credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y) := by
      funext W Y; simp only [credit, hb0]
    have mt : ∀ a, Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => ENNReal.ofReal (p z a) * ((if b0 = a then short x j0 a q.1 else 0) +
        credit G p x j0 b n ((model G).upd z a (rd q.2 a (c a))) (c + Pi.single a 1) q.1 q.2) := fun a => by
      have h1 : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => rd q.2 a (c a) := by
        have h := rd_meas.comp (measurable_snd.prodMk measurable_const : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => (q.2, (a, c a)))
        exact h
      have h2 : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => (model G).upd z a (rd q.2 a (c a)) := by
        have h := ((model G).upd_meas' z a).comp h1
        exact h
      have h3 := (credit_meas (G := G) (x := x) (j0 := j0) hp hb.meas n).comp ((h2.prodMk measurable_const).prodMk measurable_id :
        Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) => (((model G).upd z a (rd q.2 a (c a)), c + Pi.single a 1), q))
      exact ((ms a).add h3).const_mul _
    have e2 : ∀ a, mean G x N z (fun W _ => if b0 = a then short x j0 a W else 0) = if b0 = a then ENNReal.ofReal (best x j0 z - paid x j0 z a) else 0 := by
      intro a
      split_ifs
      · exact mean_short z a
      · simp [mean]
    have e3 : mean G x N z (credit G p x j0 b (n + 1) z c) =
        ENNReal.ofReal (p z b0 * (best x j0 z - paid x j0 z b0)) + ∑ a, ENNReal.ofReal (p z a) * C a := by
      rw [e1, mean_sum z Finset.univ mt]
      have h : ∀ a, mean G x N z (fun W Y => ENNReal.ofReal (p z a) * ((if b0 = a then short x j0 a W else 0) +
          credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y)) =
            (if b0 = a then ENNReal.ofReal (p z a * (best x j0 z - paid x j0 z a)) else 0) + ENNReal.ofReal (p z a) * C a := fun a => by
        have h4 := mean_mul_left (G := G) (x := x) (N := N) z (r := ENNReal.ofReal (p z a)) ENNReal.ofReal_ne_top
          (fun W Y => (if b0 = a then short x j0 a W else 0) + credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y)
        have h5 := mean_add (G := G) (x := x) (N := N) z (f := fun W _ => if b0 = a then short x j0 a W else 0)
          (g := fun W Y => credit G p x j0 b n ((model G).upd z a (rd Y a (c a))) (c + Pi.single a 1) W Y) (ms a)
        rw [h4, h5, e2, mul_add]
        congr 1
        split_ifs
        · rw [ENNReal.ofReal_mul (hp.nonneg z a)]
        · rw [mul_zero]
      rw [Finset.sum_congr rfl fun a _ => h a, Finset.sum_add_distrib, Finset.sum_ite_eq Finset.univ b0, if_pos (Finset.mem_univ _)]
    rw [e3, mix_step hx hB hB0 hp]
    simp only [mul_add, Finset.sum_add_distrib]
    rw [ENNReal.ofReal_add (Finset.sum_nonneg fun a _ => mul_nonneg (hp.nonneg z a) (hg0 a)) (Finset.sum_nonneg fun a _ => mul_nonneg (hp.nonneg z a) (hI0 a))]
    refine add_le_add ?_ ?_
    · rw [← ENNReal.ofReal_mul hρ]; exact ENNReal.ofReal_le_ofReal (hS z b0)
    · rw [ENNReal.ofReal_sum_of_nonneg fun a _ => mul_nonneg (hp.nonneg z a) (hI0 a), Finset.mul_sum]
      refine Finset.sum_le_sum fun a _ => ?_
      rw [ENNReal.ofReal_mul (hp.nonneg z a), mul_left_comm]
      exact mul_le_mul_right (h1 a) _

/-- Loss of a run, behaviour by behaviour. -/
lemma cost_eq (O : Run (seen A m N) N) (Δ : A → ℝ≥0∞) (y : A × Fin N → m → ℝ) :
    ∀ n, ∑ t ∈ Finset.range n, Δ (O.act t y) = ∑ a, (O.cnt n y a : ℝ≥0∞) * Δ a := by
  intro n
  induction n with
  | zero => simp [O.start]
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, O.step]
    simp only [Pi.add_apply, Nat.cast_add, add_mul, Finset.sum_add_distrib]
    congr 1
    rw [Finset.sum_eq_single (O.act n y)] <;> simp +contextual [Pi.single_apply]

/-- **Against every plan of every family.** -/
theorem share_le_plan {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P] (hx : ∀ s a, G.φ s a = x a)
    (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hp : Chances p) {ρ : ℝ} (hρ : 0 ≤ ρ) (hS : Shares x j0 ρ p) (N : ℕ) (z : Mem S k m)
    (F : Plans P (Mem S k m) A) (p' : P) :
    N * best x j0 z - mixV G p j0 N z ≤ ρ * (N * best x j0 z - (model G).memory.planV (fun y => y j0) 1 F N z p') := by
  have h1 := mix_le_credit (N := N) hx hB hB0 hp hρ hS N z 0 _ (lead_advice (onTape G F N z p')) fun a => by simp
  have h2 : ∀ W Y, credit G p x j0 (lead (onTape G F N z p')) N z 0 W Y ≤ total G F x j0 N (z, p', 0) W Y := fun W Y => by
    refine (credit_le hp (T := (onTape G F N z p').cnt N Y) (fun c hc => lead_lt _ hc Y) W N z 0 (by simp)).trans_eq ?_
    rw [total]
    exact (cost_eq (onTape G F N z p') (fun a => short x j0 a W) Y N).symm
  have h3 : mean G x N z (credit G p x j0 (lead (onTape G F N z p')) N z 0) ≤ mean G x N z (total G F x j0 N (z, p', 0)) :=
    lintegral_mono fun W => mul_le_mul_right (lintegral_mono fun e => h2 W _) _
  have h4 := h1.trans (mul_le_mul_right h3 _)
  rw [mean_cost (N := N) hx hB hB0 N (z, p', 0) (fun a => by simp), ← ENNReal.ofReal_mul hρ] at h4
  exact (ENNReal.ofReal_le_ofReal_iff (mul_nonneg hρ (sub_nonneg.2 (planV_le_best (j0 := j0) hx hB hB0 N z p')))).1 h4

/-! ### The rule as a policy -/

/-- Draw a behaviour with the chances `p`. -/
noncomputable def draw (hp : Chances p) : Kernel (Mem S k m) A where
  toFun z := ∑ a, ENNReal.ofReal (p z a) • Measure.dirac a
  measurable' := by
    refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
    simp only [Measure.coe_finsetSum, Finset.sum_apply, Measure.smul_apply, smul_eq_mul]
    exact Finset.measurable_sum _ fun a _ => (hp.meas a).ennreal_ofReal.mul_const _

instance (hp : Chances p) : IsMarkovKernel (draw hp) := ⟨fun z => ⟨by
  change (∑ a, ENNReal.ofReal (p z a) • Measure.dirac a) Set.univ = 1
  simp only [Measure.coe_finsetSum, Finset.sum_apply, Measure.smul_apply, smul_eq_mul, measure_univ, mul_one]
  exact hp.sum' z⟩⟩

lemma integral_draw (hp : Chances p) (z : Mem S k m) (f : A → ℝ) : ∫ a, f a ∂draw hp z = ∑ a, p z a * f a := by
  change ∫ a, f a ∂(∑ a, ENNReal.ofReal (p z a) • Measure.dirac a) = _
  rw [integral_finsetSum_measure fun a _ => (integrable_dirac (by finiteness)).smul_measure ENNReal.ofReal_ne_top]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_smul_measure, integral_dirac, ENNReal.toReal_ofReal (hp.nonneg z a), smul_eq_mul]

/-- The policy that draws from the chances read from its memory at every step. -/
noncomputable def drawPlay (G : Setup S A k m) (hp : Chances p) (z0 : Mem S k m) : Policy A (m → ℝ) where
  act j := (draw hp).comap ((model G).memory.state z0 j) ((model G).memory.measurable_state z0 j)
  markov _ := inferInstance

/-- It earns `mixV`. -/
theorem return_draw (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hp : Chances p) (z0 : Mem S k m) (N : ℕ) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N (drawPlay G hp z0) = mixV G p j0 N z0 := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have mV := mixV_meas (G := G) (j0 := j0) hp
  have hE : ∀ n z, ‖mixV G p j0 n z‖ₑ ≤ ENNReal.ofReal (coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z) := fun n z => by
    rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (mixV_env hB hB0 hp n z)
  rw [DensityModel.bayesReturn_eq one_pos hr hw]
  have h := Env.value_sub_ret (E := (model G).memory) (N := N) (x0 := z0) (hw.envelope hr) one_pos hr ENNReal.ofReal_ne_top mV hE (fun _ => rfl)
    (drawPlay G hp z0)
  rw [h, Finset.sum_eq_zero, add_zero]
  intro j hj
  have mF : Measurable fun q : Mem S k m × A => mixV G p j0 (N - 1 - j + 1) q.1 - (model G).memory.backup (fun y => y j0) 1 (mixV G p j0 (N - 1 - j)) q.1 q.2 :=
    ((mV _).comp measurable_fst).sub (Env.measurable_backup hr (mV _))
  have i1 : Integrable (fun q : Mem S k m × A => mixV G p j0 (N - 1 - j + 1) q.1 - (model G).memory.backup (fun y => y j0) 1 (mixV G p j0 (N - 1 - j)) q.1 q.2)
      ((model G).memory.visit z0 (drawPlay G hp z0) j) :=
    ((hw.envelope hr).integrable_visit one_pos ENNReal.ofReal_ne_top (F := fun z _ => mixV G p j0 (N - 1 - j + 1) z) ((mV _).comp measurable_fst) fun z _ => hE _ z).sub
      ((hw.envelope hr).integrable_visit one_pos ENNReal.ofReal_ne_top (Env.measurable_backup hr (mV _)) fun z a => (hw.envelope hr).backup_le (hE _) z a)
  have hs := (model G).memory.measurable_sa z0 (A := A) j
  rw [Env.visit, integrable_map_measure mF.aestronglyMeasurable hs.aemeasurable] at i1
  simp only [Function.comp_def] at i1
  rw [Env.visit, integral_map hs.aemeasurable mF.aestronglyMeasurable, Env.dec, Measure.integral_compProd i1, integral_eq_zero_of_ae, mul_zero]
  refine Filter.Eventually.of_forall fun h => ?_
  change ∫ a, _ ∂draw hp ((model G).memory.state z0 j h) = 0
  rw [integral_draw]
  simp only [Env.sa, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.sum, one_mul, DensityModel.look_eq]
  exact sub_self _

/-- **Within `ρ` of the Bayes optimum, for every Gaussian prior, every noise level, all features and every number of steps.** `ρ` bounds how unevenly the
rule spreads its expected loss over the behaviours. `π` is any policy, so also the optimum. -/
theorem share_ratio (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hp : Chances p) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hS : Shares x j0 ρ p) (N : ℕ) (z : Mem S k m) (π : Policy A (m → ℝ)) :
    N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N (drawPlay G hp z) ≤
      ρ * (N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N π) := by
  have h1 := (bayes_optimal G hB hB0 zero_le_one (measurable_pi_apply j0) coord_growth one_pos z N).1.2 ⟨π, rfl⟩
  obtain ⟨g, hg, e⟩ := exists_opt_plan G j0
  have h2 := share_le_plan hx hB hB0 hp hρ hS N z (solo g hg) ()
  rw [e] at h2
  rw [return_draw hB hB0]
  exact h2.trans (mul_le_mul_of_nonneg_left (sub_le_sub_left h1 _) hρ)

/-! ### Chances inverse to the predicted loss -/

open Classical in
/-- Chances proportional to `1 / ι`. If some `ι` vanish, one behaviour with `ι = 0` is taken for certain. -/
noncomputable def inverse (ι : Mem S k m → A → ℝ) (z : Mem S k m) (a : A) : ℝ :=
  if ∃ b, ι z b = 0 then (if a = pick (fun b => ι z b = 0) then 1 else 0) else (ι z a)⁻¹ / ∑ b, (ι z b)⁻¹

lemma inverse_chances {κ : ℝ} {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) : Chances (inverse ι) where
  meas a := by
    have h1 : ∀ b, MeasurableSet {z : Mem S k m | ι z b = 0} := fun b => hι.meas b (measurableSet_singleton 0)
    have h2 : MeasurableSet {z : Mem S k m | ∃ b, ι z b = 0} := by
      rw [Set.setOf_exists]; exact MeasurableSet.iUnion h1
    have h3 : Measurable fun z : Mem S k m => pick fun b => ι z b = 0 :=
      (measurable_of_countable (pick (A := A))).comp (measurable_pi_iff.2 fun b => (h1 b).mem)
    have h4 : MeasurableSet {z : Mem S k m | a = pick fun b => ι z b = 0} := by
      simp only [eq_comm (a := a)]; exact h3 (measurableSet_singleton a)
    exact Measurable.ite h2 (Measurable.ite h4 measurable_const measurable_const) ((hι.meas a).inv.div (Finset.measurable_sum _ fun b _ => (hι.meas b).inv))
  nonneg z a := by
    have h0 : ∀ b, 0 ≤ ι z b := fun b => (sub_nonneg.2 (paid_le_best x j0 z b)).trans (hι.ge z b)
    unfold inverse
    split_ifs
    · exact zero_le_one
    · exact le_rfl
    · exact div_nonneg (inv_nonneg.2 (h0 a)) (Finset.sum_nonneg fun b _ => inv_nonneg.2 (h0 b))
  sum z := by
    have h0 : ∀ b, 0 ≤ ι z b := fun b => (sub_nonneg.2 (paid_le_best x j0 z b)).trans (hι.ge z b)
    unfold inverse
    split_ifs with h
    · simp
    · push Not at h
      rw [← Finset.sum_div, div_self]
      exact (Finset.sum_pos (fun b _ => inv_pos.2 ((h0 b).lt_of_ne' (h b))) Finset.univ_nonempty).ne'

/-- Every behaviour carries the same share. -/
lemma inverse_shares {κ : ℝ} (hκ : 0 ≤ κ) {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) : Shares x j0 (κ * Fintype.card A) (inverse ι) := by
  intro z b
  have hp := inverse_chances hι
  have h1 : ∀ a, inverse ι z a * ι z a = inverse ι z b * ι z b := by
    intro a
    unfold inverse
    split_ifs with h h2 h3 h3
    · subst h2; rw [h3]
    · rw [h2, pick_spec h, mul_zero, zero_mul]
    · rw [h3, pick_spec h, mul_zero, zero_mul]
    · rw [zero_mul, zero_mul]
    · push Not at h
      rw [div_mul_eq_mul_div, div_mul_eq_mul_div, inv_mul_cancel₀ (h a), inv_mul_cancel₀ (h b)]
  calc ∑ a, inverse ι z a * (best x j0 z - paid x j0 z a) ≤ ∑ a, inverse ι z a * ι z a :=
        Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (hι.ge z a) (hp.nonneg z a)
    _ = Fintype.card A * (inverse ι z b * ι z b) := by rw [Finset.sum_congr rfl fun a _ => h1 a, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    _ ≤ Fintype.card A * (inverse ι z b * (κ * (best x j0 z - paid x j0 z b))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hι.le z b) (hp.nonneg z b)) (Nat.cast_nonneg _)
    _ = _ := by ring

/-- What a try is predicted to lose stands in for itself. -/
lemma lost_proxy (G : Setup S A k m) (x : A → k → ℝ) (j0 : m) : Proxy (S := S) x j0 1 fun z a => best x j0 z - paid x j0 z a where
  meas a := (best_meas' G x j0).sub (paid_meas a)
  ge _ _ := le_rfl
  le _ _ := (one_mul _).ge

/-- **Main theorem.** Draw each behaviour with a chance proportional to `1 / (best - paid)`, its predicted loss. Against knowing the world this
loses at most `|A|` times what any policy loses, for every Gaussian prior, every noise level, all features and every number of steps. -/
theorem share_ratio_card (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (N : ℕ) (z : Mem S k m) (π : Policy A (m → ℝ)) :
    N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N (drawPlay G (inverse_chances (lost_proxy G x j0)) z) ≤
      Fintype.card A * (N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N π) := by
  have h := share_ratio hx hB hB0 (inverse_chances (lost_proxy G x j0)) (Nat.cast_nonneg _) (by simpa using inverse_shares (S := S) zero_le_one (lost_proxy G x j0)) N z π
  exact h

/-- The same with the closed form `rivals` for the predicted loss: factor `|A| (|A| - 1)`, so 2 for two behaviours. -/
theorem rivals_share (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (N : ℕ) (z : Mem S k m) (π : Policy A (m → ℝ)) :
    N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N (drawPlay G (inverse_chances (S := S) (rivals_proxy (x := x) (j0 := j0))) z) ≤
      ((Fintype.card A : ℝ) - 1) * Fintype.card A * (N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N π) := by
  have h1 : (0 : ℝ) ≤ (Fintype.card A : ℝ) - 1 := sub_nonneg.2 (by exact_mod_cast Fintype.card_pos)
  exact share_ratio hx hB hB0 _ (by positivity) (inverse_shares h1 rivals_proxy) N z π

/-! ### Choosing by looking one step ahead -/

/-- **One step of looking ahead never loses.** `U n z` is any promise that some behaviour keeps: after its outcome, what it paid plus the new promise is
on average no less than the old one. An agent that always takes the behaviour with the best pay plus new promise earns at least `U`. -/
theorem lookahead (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {U : ℕ → Mem S k m → ℝ} (mU : ∀ n, Measurable (U n))
    (bU : ∀ n z, |U n z| ≤ coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z) (h0 : ∀ z, U 0 z ≤ 0)
    (hU : ∀ n z, ∃ a, U (n + 1) z ≤ (model G).look (fun y => y j0) 1 (U n) z a) {g : ℕ → Mem S k m → A}
    (hg : IsGreedy (fun n z a => (model G).look (fun y => y j0) 1 (U (n - 1)) z a) g) (z0 : Mem S k m) (N : ℕ) :
    U N z0 ≤ (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg.meas) := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  rw [return_solo hB hB0]
  suffices H : ∀ n z, U n z ≤ (model G).memory.planV (fun y => y j0) 1 (solo g hg.meas) n z () from H N z0
  intro n
  induction n with
  | zero => exact h0
  | succ n ih =>
    intro z
    obtain ⟨a, ha⟩ := hU n z
    refine (ha.trans (hg.le (n + 1) z a)).trans ?_
    change _ ≤ (model G).memory.backup (fun y => y j0) 1 (fun z' => (model G).memory.planV (fun y => y j0) 1 (solo g hg.meas) n z' ()) z (g (n + 1) z)
    rw [DensityModel.look_eq]
    have mP : Measurable fun z' : Mem S k m => (model G).memory.planV (fun y => y j0) 1 (solo g hg.meas) n z' () :=
      (Env.measurable_planV hr n).comp (measurable_id.prodMk measurable_const)
    have bP : ∀ z', |(model G).memory.planV (fun y => y j0) 1 (solo g hg.meas) n z' ()| ≤ _ := fun z' =>
      abs_le_of_env (hw.nonneg n z') (Env.planV_le_envelope (hw.envelope hr) n z' _)
    refine integral_mono (look_integrable hw (mU n) (bU n) z _) (look_integrable hw mP bP z _) fun y => ?_
    refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
    simp only [NNReal.coe_one, one_mul]
    exact add_le_add_right (ih _) _

/-- Some behaviour is at least as good as the draw. -/
lemma mixV_step (hp : Chances p) (n : ℕ) (z : Mem S k m) : ∃ a, mixV G p j0 (n + 1) z ≤ (model G).look (fun y => y j0) 1 (mixV G p j0 n) z a := by
  by_contra h
  push Not at h
  have h1 : ∑ a, p z a * (model G).look (fun y => y j0) 1 (mixV G p j0 n) z a ≤ ∑ a, p z a * mixV G p j0 (n + 1) z :=
    Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a).le (hp.nonneg z a)
  obtain ⟨a, ha⟩ : ∃ a, 0 < p z a := by
    by_contra h2
    push Not at h2
    have := Finset.sum_nonpos fun a (_ : a ∈ Finset.univ) => h2 a
    rw [hp.sum] at this; linarith
  have h2 : ∑ a, p z a * (model G).look (fun y => y j0) 1 (mixV G p j0 n) z a < ∑ a, p z a * mixV G p j0 (n + 1) z :=
    Finset.sum_lt_sum (fun a _ => mul_le_mul_of_nonneg_left (h a).le (hp.nonneg z a)) ⟨a, Finset.mem_univ a, mul_lt_mul_of_pos_left (h a) ha⟩
  rw [← Finset.sum_mul, hp.sum, one_mul] at h2
  exact lt_irrefl _ h2

/-- **No draws needed.** Take the behaviour whose pay plus the value of following the drawing rule afterwards is largest. This agent is
deterministic and also loses at most `ρ` times what any policy loses. It has to know the steps left and the value of the drawing rule. -/
theorem lookahead_ratio (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hp : Chances p) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hS : Shares x j0 ρ p) {g : ℕ → Mem S k m → A} (hg : IsGreedy (fun n z a => (model G).look (fun y => y j0) 1 (mixV G p j0 (n - 1)) z a) g)
    (N : ℕ) (z : Mem S k m) (π : Policy A (m → ℝ)) :
    N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N ((model G).play z N g hg.meas) ≤
      ρ * (N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N π) := by
  have h1 := lookahead hB hB0 (mixV_meas (G := G) (j0 := j0) hp) (mixV_env hB hB0 hp) (fun _ => le_rfl) (mixV_step hp) hg z N
  have h2 := share_ratio hx hB hB0 hp hρ hS N z π
  rw [return_draw hB hB0] at h2
  linarith

/-- Such an agent exists. -/
lemma exists_lookahead {U : ℕ → Mem S k m → ℝ} (mU : ∀ n, Measurable (U n)) :
    ∃ g, IsGreedy (fun n (z : Mem S k m) a => (model G).look (fun y => y j0) 1 (U (n - 1)) z a) g := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  refine exists_greedy fun n a => ?_
  have h := (Env.measurable_backup (E := (model G).memory) (γ := 1) hr (mU (n - 1))).comp (measurable_id.prodMk measurable_const : Measurable fun z => (z, a))
  simpa only [Function.comp_def, DensityModel.look_eq, id] using h

end Gaussian
end Bamdp
#print axioms Bamdp.Gaussian.share_le_plan
#print axioms Bamdp.Gaussian.return_draw
#print axioms Bamdp.Gaussian.share_ratio
#print axioms Bamdp.Gaussian.share_ratio_card
#print axioms Bamdp.Gaussian.rivals_share
#print axioms Bamdp.Gaussian.lookahead
#print axioms Bamdp.Gaussian.lookahead_ratio
#print axioms Bamdp.Gaussian.exists_lookahead
