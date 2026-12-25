import BamdpTape

/-!
# A rule within `|A| (1 + log N)` of the Bayes optimum, whatever the prior

Loss is measured against knowing the world: `N * best - return`. The rule keeps a count per behaviour and tries the one with the least
`(count + 1) * predicted loss`. `balance_ratio`: for every Gaussian prior on the pay weights, noise level, feature map and `N ≥ 1`, it loses at most
`|A| (1 + log N)` times what the best policy of all loses. The predicted loss `best - paid a` is the mean of a maximum of correlated Gaussians.
`rivals` replaces it by a sum over pairs with a closed form (`excess_eq`), which costs a further factor `|A| - 1` in the bound (`rivals_ratio`).

Assumed: finitely many behaviours with the same features in every state, so the state never affects pay; a Gaussian prior with positive definite
covariance, shared by the outcome coordinates, which are otherwise independent; Gaussian noise with known variance; no discount. The number of steps `N` is not used by the rule.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ} {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P] {F : Plans P (Mem S k m) A}

/-- The outcomes within the counts `c`; the others are blanked. -/
def restr (c : A → ℕ) (y : A × Fin N → m → ℝ) : A × Fin N → m → ℝ := fun i => if (i.2 : ℕ) < c i.1 then y i else 0

lemma restr_meas (c : A → ℕ) : Measurable (restr (m := m) (N := N) c) := by
  refine measurable_pi_iff.2 fun i => ?_
  by_cases h : (i.2 : ℕ) < c i.1
  · simp only [restr, h, if_true]; exact measurable_pi_apply i
  · simp only [restr, h, if_false]; exact measurable_const

lemma restr_restr {c d : A → ℕ} (h : c ≤ d) (y : A × Fin N → m → ℝ) : restr c (restr d y) = restr c y := by
  funext i
  by_cases h1 : (i.2 : ℕ) < c i.1
  · simp [restr, h1, h1.trans_le (h i.1)]
  · simp [restr, h1]

/-- A world and the noise of every try. -/
abbrev Draw (A k m : Type*) (N : ℕ) := (m → k → ℝ) × (A × Fin N → m → ℝ)

/-- The outcomes of a draw. -/
def outs (x : A → k → ℝ) (ω : Draw A k m N) : A × Fin N → m → ℝ := tape x ω.1 ω.2

/-- What outcomes within the counts `c` decide. -/
@[instance_reducible] def info (x : A → k → ℝ) (m : Type*) (N : ℕ) (c : A → ℕ) : MeasurableSpace (Draw A k m N) :=
  MeasurableSpace.comap (fun ω => restr c (outs x ω)) inferInstance

lemma info_mono : Monotone (info (A := A) (k := k) x m N) := by
  rintro c d h _ ⟨D, mD, rfl⟩
  refine ⟨restr c ⁻¹' D, restr_meas c mD, ?_⟩
  ext ω; simp only [Set.mem_preimage, restr_restr h]

lemma outs_meas : Measurable (outs (N := N) (m := m) x) := tape_meas x

lemma info_le (c : A → ℕ) : info x m N c ≤ (inferInstance : MeasurableSpace (Draw A k m N)) := by
  rintro _ ⟨D, mD, rfl⟩
  exact (restr_meas c).comp outs_meas mD

/-- Law of a draw under the belief `z`. -/
noncomputable def law (G : Setup S A k m) (N : ℕ) (z : Mem S k m) : Measure (Draw A k m N) :=
  (volume.withDensity fun W => ENNReal.ofReal ((model G).belief z W)).prod (Measure.pi fun _ : A × Fin N => hiss m G.v)

lemma lintegral_law (z : Mem S k m) {f : (m → k → ℝ) → (A × Fin N → m → ℝ) → ℝ≥0∞}
    (hf : Measurable fun p : (m → k → ℝ) × (A × Fin N → m → ℝ) => f p.1 p.2) :
    ∫⁻ ω, f ω.1 (outs x ω) ∂law G N z = mean G x N z f := by
  haveI := hiss_prob (m := m) G.v_pos
  have h1 : Measurable fun ω : Draw A k m N => f ω.1 (outs x ω) := by
    have h := hf.comp (measurable_fst.prodMk (outs_meas (N := N) (m := m) (x := x)))
    exact h
  have h2 : Measurable fun W => ∫⁻ e, f W (tape x W e) ∂Measure.pi fun _ : A × Fin N => hiss m G.v := h1.lintegral_prod_right'
  rw [law, lintegral_prod _ h1.aemeasurable]
  exact lintegral_withDensity_eq_lintegral_mul _ (belief_meas_at z).ennreal_ofReal h2

/-- A walk stands the same whether or not the outcomes beyond its counts are blanked. -/
lemma walk_restr (n : ℕ) (s : Stage S A k m P) (c : A → ℕ) (y : A × Fin N → m → ℝ) (t : ℕ)
    (h : (walk G F n s y t).2.2 = c ∨ (walk G F n s (restr c y) t).2.2 = c) : walk G F n s y t = walk G F n s (restr c y) t := by
  rcases h with h | h
  · refine walk_congr_lt t fun i hi => ?_
    rw [h] at hi; simp [restr, hi]
  · refine (walk_congr_lt t fun i hi => ?_).symm
    rw [h] at hi; simp [restr, hi]

/-- Following a plan is a way of trying behaviours. -/
noncomputable def toRun (G : Setup S A k m) (F : Plans P (Mem S k m) A) (x : A → k → ℝ) (N : ℕ) (z : Mem S k m) (p : P) :
    Run (info x m N) N where
  cnt t ω := (walk G F N (z, p, 0) (outs x ω) t).2.2
  act t ω := did G F N (z, p, 0) (outs x ω) t
  start _ := rfl
  step _ _ := rfl
  adapted t _ c a := by
    refine ⟨{y | (walk G F N (z, p, 0) y t).2.2 = c ∧ did G F N (z, p, 0) y t = a}, ?_, ?_⟩
    · exact ((walk_meas N _ t).snd.snd (measurableSet_singleton c)).inter (did_meas N _ t (measurableSet_singleton a))
    · ext ω
      simp only [Set.mem_preimage, Set.mem_setOf_eq, did]
      constructor
      · rintro ⟨h1, h2⟩
        have h := walk_restr (G := G) (F := F) N (z, p, 0) c (outs x ω) t (Or.inr h1)
        rw [h]; exact ⟨h1, h2⟩
      · rintro ⟨h1, h2⟩
        have h := walk_restr (G := G) (F := F) N (z, p, 0) c (outs x ω) t (Or.inl h1)
        rw [← h]; exact ⟨h1, h2⟩

/-- Along the plan, one more than the count times the predicted loss of what it tries is at most `κ` times that of any behaviour. -/
def Even (G : Setup S A k m) (F : Plans P (Mem S k m) A) (x : A → k → ℝ) (j0 : m) (κ : ℝ) (N : ℕ) (z : Mem S k m) (p : P) : Prop :=
  ∀ (y : A × Fin N → m → ℝ), ∀ t < N, ∀ b,
    (((walk G F N (z, p, 0) y t).2.2 (did G F N (z, p, 0) y t) : ℝ) + 1) *
        (best x j0 (walk G F N (z, p, 0) y t).1 - paid x j0 (walk G F N (z, p, 0) y t).1 (did G F N (z, p, 0) y t)) ≤
      κ * ((((walk G F N (z, p, 0) y t).2.2 b : ℝ) + 1) *
        (best x j0 (walk G F N (z, p, 0) y t).1 - paid x j0 (walk G F N (z, p, 0) y t).1 b))

lemma piece (hx : ∀ s a, G.φ s a = x a) (z : Mem S k m) (p : P) {c : A → ℕ} (hc : ∀ a, c a ≤ N) (t : ℕ) (b : A)
    {D' : Set (A × Fin N → m → ℝ)} (mD : MeasurableSet D')
    (hD : ∀ ω : Draw A k m N, restr c (outs x ω) ∈ D' → (walk G F N (z, p, 0) (outs x ω) t).2.2 = c) :
    ∫⁻ ω in (fun ω => restr c (outs x ω)) ⁻¹' D', short x j0 b ω.1 ∂law G N z =
      mean G x N z fun _ Y => hit G F c N (z, p, 0) t (fun Y => D'.indicator (fun _ => (1 : ℝ≥0∞)) (restr c Y)) Y * gap G F x j0 b N (z, p, 0) t Y := by
  have mg : Measurable fun Y : A × Fin N → m → ℝ => D'.indicator (fun _ => (1 : ℝ≥0∞)) (restr c Y) := (measurable_const.indicator mD).comp (restr_meas c)
  have mS : MeasurableSet ((fun ω : Draw A k m N => restr c (outs x ω)) ⁻¹' D') := (restr_meas c).comp outs_meas mD
  have m1 : Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) =>
      hit G F c N (z, p, 0) t (fun Y => D'.indicator (fun _ => (1 : ℝ≥0∞)) (restr c Y)) q.2 * short x j0 b q.1 :=
    ((hit_meas c N (z, p, 0) t mg).comp measurable_snd).mul ((short_meas b).comp measurable_fst)
  rw [← mean_known hx b c hc t N (z, p, 0) _ mg fun y y' h => by
    have e : restr c y = restr c y' := by
      funext i
      by_cases hi : (i.2 : ℕ) < c i.1
      · simp only [restr, hi, if_true]; exact h i (Nat.zero_le _) hi
      · simp [restr, hi]
    simp only [e]]
  rw [← lintegral_law z m1, ← lintegral_indicator mS]
  refine lintegral_congr fun ω => ?_
  by_cases h : restr c (outs x ω) ∈ D'
  · rw [Set.indicator_of_mem (show ω ∈ (fun ω => restr c (outs x ω)) ⁻¹' D' from h), hit, if_pos (hD ω h), Set.indicator_of_mem h, one_mul]
  · rw [Set.indicator_of_notMem (show ω ∉ (fun ω => restr c (outs x ω)) ⁻¹' D' from h), hit, Set.indicator_of_notMem h, ite_self, zero_mul]

lemma toRun_balanced (hx : ∀ s a, G.φ s a = x a) {κ : ℝ} (hκ : 0 ≤ κ) {z : Mem S k m} {p : P} (hF : Even G F x j0 κ N z p) :
    (toRun G F x N z p).Balanced (law G N z) (fun b ω => short x j0 b ω.1) (ENNReal.ofReal κ) := by
  intro t ht c a b D hD hsub
  obtain ⟨D', mD, rfl⟩ := hD
  by_cases hc : ∀ a, c a ≤ N
  · have h1 : ∀ ω : Draw A k m N, restr c (outs x ω) ∈ D' → (walk G F N (z, p, 0) (outs x ω) t).2.2 = c := fun ω h => (hsub h).1
    have h2 : ∀ ω : Draw A k m N, restr c (outs x ω) ∈ D' → did G F N (z, p, 0) (outs x ω) t = a := fun ω h => (hsub h).2
    have mg : Measurable fun Y : A × Fin N → m → ℝ => D'.indicator (fun _ => (1 : ℝ≥0∞)) (restr c Y) := (measurable_const.indicator mD).comp (restr_meas c)
    have mm : ∀ b, Measurable fun q : (m → k → ℝ) × (A × Fin N → m → ℝ) =>
        hit G F c N (z, p, 0) t (fun Y => D'.indicator (fun _ => (1 : ℝ≥0∞)) (restr c Y)) q.2 * gap G F x j0 b N (z, p, 0) t q.2 := fun b =>
      ((hit_meas c N (z, p, 0) t mg).mul (gap_meas b N (z, p, 0) t)).comp measurable_snd
    have mo : ∀ b, Measurable fun ω : Draw A k m N => hit G F c N (z, p, 0) t (fun Y => D'.indicator (fun _ => (1 : ℝ≥0∞)) (restr c Y)) (outs x ω) *
        gap G F x j0 b N (z, p, 0) t (outs x ω) := fun b => by
      have h := (mm b).comp (measurable_fst.prodMk (outs_meas (N := N) (m := m) (x := x)))
      exact h
    rw [piece hx z p hc t a mD h1, piece hx z p hc t b mD h1, ← lintegral_law z (mm a), ← lintegral_law z (mm b),
      ← lintegral_const_mul _ (mo a), ← lintegral_const_mul _ (mo b), ← lintegral_const_mul _ ((mo b).const_mul _)]
    refine lintegral_mono fun ω => ?_
    by_cases h : restr c (outs x ω) ∈ D'
    · have h3 := hF (outs x ω) t ht b
      rw [h2 ω h, h1 ω h] at h3
      have h4 := ENNReal.ofReal_le_ofReal h3
      rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul hκ, ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_add (by positivity) one_pos.le,
        ENNReal.ofReal_add (by positivity) one_pos.le, ENNReal.ofReal_natCast, ENNReal.ofReal_natCast, ENNReal.ofReal_one] at h4
      simp only [hit, if_pos (h1 ω h), Set.indicator_of_mem h, one_mul]
      exact h4
    · simp only [hit, Set.indicator_of_notMem h, ite_self, zero_mul, mul_zero, le_refl]
  · have : (fun ω : Draw A k m N => restr c (outs x ω)) ⁻¹' D' = ∅ := Set.eq_empty_of_forall_notMem fun ω hω => hc fun a => by
      have h1 := (hsub hω).1
      have h2 := (toRun G F x N z p).sum_cnt t ω
      rw [h1] at h2
      exact ((Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ a)).trans_eq h2).trans ht.le
    simp [this]

lemma toRun_cost (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (z : Mem S k m) (p : P) :
    ∫⁻ ω, (toRun G F x N z p).cost (fun b ω => short x j0 b ω.1) N ω ∂law G N z =
      ENNReal.ofReal (N * best x j0 z - (model G).memory.planV (fun y => y j0) 1 F N z p) := by
  rw [← mean_cost (N := N) hx hB hB0 N (z, p, 0) (fun a => by simp), ← lintegral_law z (total_meas N (z, p, 0))]
  rfl

/-- **An even plan is within `κ |A| (1 + log N)` of every plan of every family**, in loss against knowing the world, whatever the prior. -/
theorem even_le_plan {P' : Type*} [MeasurableSpace P'] [Countable P'] [MeasurableSingletonClass P'] (hx : ∀ s a, G.φ s a = x a)
    (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {κ : ℝ} (hκ : 0 ≤ κ) (hN : 1 ≤ N) {z : Mem S k m} {p : P} (hF : Even G F x j0 κ N z p)
    (F' : Plans P' (Mem S k m) A) (p' : P') :
    N * best x j0 z - (model G).memory.planV (fun y => y j0) 1 F N z p ≤
      κ * (Fintype.card A * (1 + Real.log N)) * (N * best x j0 z - (model G).memory.planV (fun y => y j0) 1 F' N z p') := by
  have h := balanced_le (μ := law G N z) info_mono info_le (Δ := fun b ω => short x j0 b ω.1) (fun b => (short_meas b).comp measurable_fst)
    (toRun G F' x N z p') (toRun_balanced hx hκ hF) hN
  have hl : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have h0 := planV_le_best (j0 := j0) (F := F') hx hB hB0 N z p'
  rw [toRun_cost hx hB hB0, toRun_cost hx hB hB0, ← ENNReal.ofReal_mul hκ, ← ENNReal.ofReal_mul (by positivity)] at h
  exact (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (by positivity) (sub_nonneg.2 h0))).1 h

/-- The Bayes optimum is the value of a plan. -/
lemma exists_opt_plan (G : Setup S A k m) (j0 : m) : ∃ (g : ℕ → Mem S k m → A) (hg : ∀ n, Measurable (g n)), ∀ n z,
    (model G).memory.planV (fun y => y j0) 1 (solo g hg) n z () = (model G).V (fun y => y j0) 1 n z := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  obtain ⟨g, hg⟩ := DensityModel.exists_greedy_Qopt (D := model G) (γ := 1) hr
  have hg' : IsGreedy ((model G).memory.Qstar (fun y => y j0) 1) g := by rwa [DensityModel.Qopt_eq]
  refine ⟨g, hg.meas, fun n => ?_⟩
  induction n with
  | zero => intro z; rfl
  | succ n ih =>
    intro z
    have h1 : (model G).memory.Vstar (fun y => y j0) 1 (n + 1) z = _ := hg'.claimed_eq n z
    rw [← DensityModel.V_eq, h1]
    simp only [Env.planV, Env.Qstar]
    congr 1
    funext z'
    rw [DensityModel.V_eq]
    exact ih z'

/-- **An even plan is within `κ |A| (1 + log N)` of the Bayes optimum**, in loss against knowing the world, whatever the prior. -/
theorem even_le_V (hx : ∀ s a, G.φ s a = x a)
    (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {κ : ℝ} (hκ : 0 ≤ κ) (hN : 1 ≤ N) {z : Mem S k m} {p : P} (hF : Even G F x j0 κ N z p) :
    N * best x j0 z - (model G).memory.planV (fun y => y j0) 1 F N z p ≤
      κ * (Fintype.card A * (1 + Real.log N)) * (N * best x j0 z - (model G).V (fun y => y j0) 1 N z) := by
  obtain ⟨g, hg, e⟩ := exists_opt_plan G j0
  have h := even_le_plan hx hB hB0 hκ hN hF (solo g hg) ()
  rwa [e] at h

end Gaussian
end Bamdp

namespace Bamdp
namespace Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ}

/-- `ι z a` stands in for the predicted loss of `a`: never less, at most `κ` times it. The predicted loss itself has `κ = 1`. -/
structure Proxy (x : A → k → ℝ) (j0 : m) (κ : ℝ) (ι : Mem S k m → A → ℝ) : Prop where
  meas : ∀ a, Measurable fun z => ι z a
  ge : ∀ z a, best x j0 z - paid x j0 z a ≤ ι z a
  le : ∀ z a, ι z a ≤ κ * (best x j0 z - paid x j0 z a)

/-- Tries, given counts and memory, a behaviour with the least `(count + 1) * ι`. -/
structure Balances (ι : Mem S k m → A → ℝ) {C : Type*} [MeasurableSpace C] (num : C → A → ℕ) (sel : C × Mem S k m → A) : Prop where
  meas : Measurable sel
  least : ∀ c z a, ((num c (sel (c, z)) : ℝ) + 1) * ι z (sel (c, z)) ≤ ((num c a : ℝ) + 1) * ι z a

lemma exists_balances {κ : ℝ} {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) {C : Type*} [MeasurableSpace C] {num : C → A → ℕ}
    (hn : ∀ a, Measurable fun c => num c a) : ∃ sel, Balances ι num sel := by
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun (_ : ℕ) (q : C × Mem S k m) a => -(((num q.1 a : ℝ) + 1) * ι q.2 a)) fun _ a => by
    have h1 : Measurable fun q : C × Mem S k m => ((num q.1 a : ℕ) : ℝ) := measurable_from_top.comp ((hn a).comp measurable_fst)
    exact ((h1.add_const 1).mul ((hι.meas a).comp measurable_snd)).neg
  exact ⟨g 0, hg.meas 0, fun c z a => by have := hg.le 0 (c, z) a; linarith⟩

lemma Balances.even {κ : ℝ} {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) {C : Type*} [MeasurableSpace C] {num : C → A → ℕ}
    {sel : C × Mem S k m → A} (h : Balances ι num sel) (c : C) (z : Mem S k m) (b : A) :
    ((num c (sel (c, z)) : ℝ) + 1) * (best x j0 z - paid x j0 z (sel (c, z))) ≤ κ * (((num c b : ℝ) + 1) * (best x j0 z - paid x j0 z b)) :=
  calc _ ≤ ((num c (sel (c, z)) : ℝ) + 1) * ι z (sel (c, z)) := mul_le_mul_of_nonneg_left (hι.ge _ _) (by positivity)
    _ ≤ ((num c b : ℝ) + 1) * ι z b := h.least c z b
    _ ≤ ((num c b : ℝ) + 1) * (κ * (best x j0 z - paid x j0 z b)) := mul_le_mul_of_nonneg_left (hι.le _ _) (by positivity)
    _ = _ := by ring

/-! ### The rule read from a memory that holds counts -/

/-- With the counts in the memory, the rule needs nothing else. -/
lemma even_solo {κ : ℝ} {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) {num : S → A → ℕ} (hnum : ∀ s a y, num (G.move s a y) = num s + Pi.single a 1)
    {sel : S × Mem S k m → A} (h : Balances ι num sel) {z : Mem S k m} (h0 : num z.1 = 0) :
    Even G (solo (fun _ z => sel (z.1, z)) fun _ => h.meas.comp (measurable_fst.prodMk measurable_id)) x j0 κ N z () := by
  intro y t _ b
  have key : ∀ t, num (walk G (solo (fun _ z => sel (z.1, z)) fun _ => h.meas.comp (measurable_fst.prodMk measurable_id)) N (z, (), 0) y t).1.1 =
      (walk G (solo (fun _ z => sel (z.1, z)) fun _ => h.meas.comp (measurable_fst.prodMk measurable_id)) N (z, (), 0) y t).2.2 := by
    intro t
    induction t with
    | zero => exact h0
    | succ t ih => rw [walk]; exact (hnum _ _ _).trans (by rw [ih]; rfl)
  rw [← key t]
  exact h.even hι _ _ b

/-- **The balancing rule against the Bayes optimum.** The memory holds how often each behaviour was tried. The rule tries a behaviour with
the least `(count + 1) * ι`. For every prior, every noise level, all features and every `N ≥ 1` it loses, against knowing the world, at most
`κ |A| (1 + log N)` times what the best policy `π` of all loses. -/
theorem balance_ratio (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {κ : ℝ} (hκ : 0 ≤ κ) {ι : Mem S k m → A → ℝ}
    (hι : Proxy x j0 κ ι) {num : S → A → ℕ} (hnum : ∀ s a y, num (G.move s a y) = num s + Pi.single a 1) {sel : S × Mem S k m → A}
    (h : Balances ι num sel) (hN : 1 ≤ N) {z : Mem S k m} (h0 : num z.1 = 0) (π : Policy A (m → ℝ)) :
    N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N ((model G).play z N (fun _ z => sel (z.1, z)) fun _ =>
        h.meas.comp (measurable_fst.prodMk measurable_id)) ≤
      κ * (Fintype.card A * (1 + Real.log N)) * (N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N π) := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have h1 := (bayes_optimal G hB hB0 zero_le_one hr coord_growth one_pos z N).1.2 ⟨π, rfl⟩
  have h2 := even_le_V hx hB hB0 hκ hN (even_solo (G := G) (N := N) hι hnum h h0)
  have hl : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  rw [return_solo hB hB0]
  refine h2.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  exact sub_le_sub_left h1 _

/-! ### The rule as a plan that carries its own counts -/

/-- One more, up to `N`. -/
def bump (c : A → Fin (N + 1)) (a : A) : A → Fin (N + 1) := fun b => if b = a then ⟨min N (c b + 1), by omega⟩ else c b

/-- Counts and the next behaviour; the behaviour after that is chosen by `sel`. -/
def balance (N : ℕ) (sel : (A → Fin (N + 1)) × Mem S k m → A) (hs : Measurable sel) : Plans ((A → Fin (N + 1)) × A) (Mem S k m) A where
  act _ p _ := p.2
  next _ p z := (bump p.1 p.2, sel (bump p.1 p.2, z))
  act_meas _ := measurable_fst.snd
  next_meas _ _ := measurable_const.prodMk (hs.comp (measurable_const.prodMk measurable_id))

lemma even_balance {κ : ℝ} {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) {sel : (A → Fin (N + 1)) × Mem S k m → A}
    (h : Balances ι (fun c a => (c a : ℕ)) sel) (z : Mem S k m) : Even G (balance N sel h.meas) x j0 κ N z (0, sel (0, z)) := by
  intro y t ht b
  have hsum : ∀ t, ∑ a, (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.2 a = t := by
    intro t
    induction t with
    | zero => simp [walk]
    | succ t ih => simp only [walk, stage, Pi.add_apply, Finset.sum_add_distrib, ih]; simp
  have key : ∀ t ≤ N, (∀ a, ((walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.1.1 a : ℕ) =
      (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.2 a) ∧ (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.1.2 =
        sel ((walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.1.1, (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).1) := by
    intro t
    induction t with
    | zero => intro _; exact ⟨fun a => by simp [walk], rfl⟩
    | succ t ih =>
      intro ht
      refine ⟨fun a => ?_, rfl⟩
      have h1 := (ih (Nat.le_of_succ_le ht)).1 a
      have h2 : (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.2 a ≤ t :=
        (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ a)).trans_eq (hsum t)
      simp only [walk, stage, balance, bump, Pi.add_apply, Pi.single_apply] at h1 h2 ⊢
      split_ifs with e
      · simp only [h1]; omega
      · simp only [h1, add_zero]
  obtain ⟨h1, h2⟩ := key t ht.le
  have h3 := h.even hι (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).2.1.1 (walk G (balance N sel h.meas) N (z, (0, sel (0, z)), 0) y t).1 b
  rw [← h2, h1, h1] at h3
  exact h3

/-- The value of the balancing plan is within `κ |A| (1 + log N)` of the Bayes value. -/
theorem balance_plan_ratio (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {κ : ℝ} (hκ : 0 ≤ κ)
    {ι : Mem S k m → A → ℝ} (hι : Proxy x j0 κ ι) {sel : (A → Fin (N + 1)) × Mem S k m → A} (h : Balances ι (fun c a => (c a : ℕ)) sel)
    (hN : 1 ≤ N) (z : Mem S k m) :
    N * best x j0 z - (model G).memory.planV (fun y => y j0) 1 (balance N sel h.meas) N z (0, sel (0, z)) ≤
      κ * (Fintype.card A * (1 + Real.log N)) * (N * best x j0 z - (model G).V (fun y => y j0) 1 N z) :=
  even_le_V hx hB hB0 hκ hN (even_balance hι h z)

end Gaussian
end Bamdp

namespace Bamdp
namespace Gaussian

/-- Mean of the positive part of a Gaussian with mean `μ` and variance `s`. -/
noncomputable def excess (μ s : ℝ) : ℝ := ∫ u, max 0 u ∂gaussianReal μ s.toNNReal

/-- It has the usual closed form: density at 0 and the chance of being positive. -/
theorem excess_eq (μ : ℝ) {s : ℝ} (hs : 0 < s) :
    excess μ s = s * gaussianPDFReal μ s.toNNReal 0 + μ * (gaussianReal μ s.toNNReal).real (Set.Ioi 0) := by
  have hv : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have hc : ((s.toNNReal : ℝ≥0) : ℝ) = s := Real.coe_toNNReal _ hs.le
  have i1 : Integrable (fun u => gaussianPDFReal μ s.toNNReal u) := integrable_gaussianPDFReal _ _
  have i0 : Integrable (fun u : ℝ => u) (gaussianReal μ s.toNNReal) := (memLp_id_gaussianReal 1).integrable le_rfl
  have i2 : Integrable (fun u => gaussianPDFReal μ s.toNNReal u * u) := by
    rw [gaussianReal_of_var_ne_zero _ hv, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at i0
    simpa [toReal_gaussianPDF] using i0
  have hd : ∀ u : ℝ, HasDerivAt (fun u => -(s * gaussianPDFReal μ s.toNNReal u)) (gaussianPDFReal μ s.toNNReal u * u - μ * gaussianPDFReal μ s.toNNReal u) u := by
    intro u
    have h1 : HasDerivAt (fun u : ℝ => -(u - μ) ^ 2 / (2 * s)) (-(u - μ) / s) u := by
      have h := (((((hasDerivAt_id' u).sub_const μ).fun_pow 2).fun_neg).div_const (2 * s))
      refine h.congr_deriv ?_
      push_cast; field_simp
    have h2 := ((h1.exp.const_mul (√(2 * Real.pi * s))⁻¹).const_mul s).neg
    simp only [gaussianPDFReal_def, hc]
    convert h2 using 1
    field_simp
  have hlim : Filter.Tendsto (fun u => -(s * gaussianPDFReal μ s.toNNReal u)) Filter.atTop (nhds 0) := by
    have i3 : IntegrableOn (fun u => gaussianPDFReal μ s.toNNReal u * u - μ * gaussianPDFReal μ s.toNNReal u) (Set.Ioi 0) :=
      (i2.sub (i1.const_mul μ)).integrableOn
    exact tendsto_zero_of_hasDerivAt_of_integrableOn_Ioi (a := 0) (fun u _ => hd u) i3 (i1.const_mul s).neg.integrableOn
  have h := integral_Ioi_of_hasDerivAt_of_tendsto (a := 0) (hd 0).continuousAt.continuousWithinAt (fun u _ => hd u)
    (i2.sub (i1.const_mul μ)).integrableOn hlim
  rw [integral_sub i2.integrableOn (i1.const_mul μ).integrableOn, integral_const_mul] at h
  have e1 : (gaussianReal μ s.toNNReal).real (Set.Ioi 0) = ∫ u in Set.Ioi 0, gaussianPDFReal μ s.toNNReal u := by
    rw [measureReal_def, gaussianReal_apply_eq_integral _ hv, ENNReal.toReal_ofReal (setIntegral_nonneg measurableSet_Ioi fun u _ => gaussianPDFReal_nonneg _ _ _)]
  have e2 : excess μ s = ∫ u in Set.Ioi 0, gaussianPDFReal μ s.toNNReal u * u := by
    rw [excess, integral_gaussianReal_eq_integral_smul hv, ← integral_indicator measurableSet_Ioi]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    by_cases hu : 0 < u
    · simp [Set.indicator_of_mem (show u ∈ Set.Ioi 0 from hu), max_eq_right hu.le]
    · simp [Set.indicator_of_notMem (show u ∉ Set.Ioi 0 from hu), max_eq_left (not_lt.1 hu)]
  rw [e2, e1]; linarith

lemma excess_meas : Measurable fun q : ℝ × ℝ => excess q.1 q.2 := by
  have e : ∀ μ s : ℝ, excess μ s = ∫ t, max 0 (√s * t + μ) ∂gaussianReal 0 1 := fun μ s => by
    have h1 : (gaussianReal 0 1).map (fun t => √s * t + μ) = gaussianReal μ s.toNNReal := by
      have h2 := gaussianReal_map_const_mul (μ := 0) (v := 1) (√s)
      have h3 := gaussianReal_map_add_const (μ := √s * 0) (v := NNReal.mk (√s ^ 2) (sq_nonneg _) * 1) μ
      rw [← h2, Measure.map_map (by fun_prop) (by fun_prop)] at h3
      refine h3.trans ?_
      congr 1
      · simp
      · ext; simp only [mul_one, NNReal.coe_mk, Real.coe_toNNReal']
        rcases le_total 0 s with h | h
        · rw [Real.sq_sqrt h, max_eq_left h]
        · rw [Real.sqrt_eq_zero_of_nonpos h, max_eq_right h]; norm_num
    have h4 : Measurable fun u : ℝ => max 0 u := measurable_const.max measurable_id
    rw [excess, ← h1, integral_map (by fun_prop) h4.aestronglyMeasurable]
  simp only [e]
  have h : StronglyMeasurable fun q : (ℝ × ℝ) × ℝ => max 0 (√q.1.2 * q.2 + q.1.1) := by
    refine Measurable.stronglyMeasurable ?_
    fun_prop
  exact h.integral_prod_right'.measurable

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ}

/-- Predicted amount by which other behaviours beat `a`, summed over them one pair at a time. Read from the memory in closed form. -/
noncomputable def rivals (x : A → k → ℝ) (j0 : m) (z : Mem S k m) (a : A) : ℝ :=
  ∑ b, excess (paid x j0 z b - paid x j0 z a) ((x b - x a) ⬝ᵥ z.2.1.1 *ᵥ (x b - x a))

lemma pair_eq (z : Mem S k m) (a b : A) : excess (paid x j0 z b - paid x j0 z a) ((x b - x a) ⬝ᵥ z.2.1.1 *ᵥ (x b - x a)) =
    ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 ((x b - x a) ⬝ᵥ w) := by
  rw [lin_integral z.2.1.2 _ (x b - x a) (measurable_const.max measurable_id : Measurable fun u : ℝ => max 0 u), excess, paid, paid, ← sub_dotProduct]

lemma pos_integrable (z : Mem S k m) (c : k → ℝ) : Integrable fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 (c ⬝ᵥ w) :=
  aff_integrable (g := fun u => max 0 u) (D := 0) (M := 1) z c (measurable_const.max measurable_id) fun u => by
    rw [abs_of_nonneg (le_max_left _ _), zero_add, one_mul]; exact max_le (abs_nonneg _) (le_abs_self _)

lemma lost_eq (z : Mem S k m) (a : A) : best x j0 z - paid x j0 z a =
    ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * (top x w - x a ⬝ᵥ w) := by
  simp only [mul_sub]
  rw [integral_sub (top_integrable x z.2.1.2 _) (lin_integrable' z.2.1.2 _ _), ← best_eq, lin_mean z.2.1.2]; rfl

lemma lost_integrable (z : Mem S k m) (a : A) : Integrable fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * (top x w - x a ⬝ᵥ w) := by
  simp only [mul_sub]; exact (top_integrable x z.2.1.2 _).sub (lin_integrable' z.2.1.2 _ _)

lemma rivals_meas (a : A) : Measurable fun z : Mem S k m => rivals x j0 z a := by
  refine Finset.measurable_sum _ fun b _ => ?_
  have h0 : Measurable fun z : Mem S k m => (x b - x a) ⬝ᵥ z.2.1.1 *ᵥ (x b - x a) :=
    meas_dot measurable_const (meas_mulVec (measurable_subtypeVal.comp measurable_snd.fst) measurable_const)
  have h1 : Measurable fun z : Mem S k m => (paid x j0 z b - paid x j0 z a, (x b - x a) ⬝ᵥ z.2.1.1 *ᵥ (x b - x a)) :=
    ((paid_meas b).sub (paid_meas a)).prodMk h0
  have h2 := excess_meas.comp h1
  exact h2

/-- The sum over pairs is at least the predicted loss and at most `|A| - 1` times it. -/
theorem rivals_proxy : Proxy (S := S) x j0 ((Fintype.card A : ℝ) - 1) (rivals x j0) where
  meas := rivals_meas
  ge z a := by
    simp only [rivals, pair_eq]
    rw [lost_eq, ← integral_finsetSum _ fun b _ => pos_integrable z (x b - x a)]
    refine integral_mono (lost_integrable z a) (integrable_finsetSum _ fun b _ => pos_integrable z (x b - x a)) fun w => ?_
    refine (mul_le_mul_of_nonneg_left ?_ (normalVec_nonneg _ _ _)).trans_eq (Finset.mul_sum _ _ _)
    rw [sub_le_iff_le_add]
    refine ciSup_le fun b => ?_
    have h1 := Finset.single_le_sum (f := fun b => max 0 ((x b - x a) ⬝ᵥ w)) (fun _ _ => le_max_left _ _) (Finset.mem_univ b)
    have h2 : (x b - x a) ⬝ᵥ w ≤ _ := (le_max_right 0 _).trans h1
    rw [sub_dotProduct] at h2
    linarith
  le z a := by
    have h0 : ∀ b, ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 ((x b - x a) ⬝ᵥ w) ≤ best x j0 z - paid x j0 z a := fun b => by
      rw [lost_eq]
      refine integral_mono (pos_integrable z _) (lost_integrable z a) fun w => mul_le_mul_of_nonneg_left ?_ (normalVec_nonneg _ _ _)
      refine max_le (sub_nonneg.2 (le_top x w a)) ?_
      rw [sub_dotProduct]; exact sub_le_sub_right (le_top x w b) _
    simp only [rivals, pair_eq]
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ a)]
    simp only [sub_self, zero_dotProduct, max_self, mul_zero, integral_zero, add_zero]
    refine (Finset.sum_le_sum fun b _ => h0 b).trans_eq ?_
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, nsmul_eq_mul, Nat.cast_sub Fintype.card_pos, Nat.cast_one]

/-- A selector for the least `(count + 1) * rivals` exists, and the rule that uses it, with the counts in the memory, loses against knowing the
world at most `|A| (|A| - 1) (1 + log N)` times what the best policy of all loses. No condition on prior, noise, features or `N ≥ 1`. -/
theorem rivals_ratio (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {num : S → A → ℕ}
    (hm : ∀ a, Measurable fun s => num s a) (hnum : ∀ s a y, num (G.move s a y) = num s + Pi.single a 1) :
    ∃ (sel : S × Mem S k m → A) (h : Balances (rivals x j0) num sel), ∀ N : ℕ, 1 ≤ N → ∀ z : Mem S k m, num z.1 = 0 → ∀ π : Policy A (m → ℝ),
      N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N ((model G).play z N (fun _ z => sel (z.1, z)) fun _ =>
          h.meas.comp (measurable_fst.prodMk measurable_id)) ≤
        ((Fintype.card A : ℝ) - 1) * (Fintype.card A * (1 + Real.log N)) *
          (N * best x j0 z - (model G).bayesReturn (fun y => y j0) 1 z N π) := by
  obtain ⟨sel, h⟩ := exists_balances (S := S) (rivals_proxy (x := x) (j0 := j0)) hm
  have h1 : (0 : ℝ) ≤ (Fintype.card A : ℝ) - 1 := sub_nonneg.2 (by exact_mod_cast Fintype.card_pos)
  exact ⟨sel, h, fun N hN z h0 π => balance_ratio hx hB hB0 h1 rivals_proxy hnum h hN h0 π⟩

end Gaussian
end Bamdp
#print axioms Bamdp.Gaussian.even_le_plan
#print axioms Bamdp.Gaussian.even_le_V
#print axioms Bamdp.Gaussian.balance_ratio
#print axioms Bamdp.Gaussian.balance_plan_ratio
#print axioms Bamdp.Gaussian.excess_eq
#print axioms Bamdp.Gaussian.rivals_proxy
#print axioms Bamdp.Gaussian.rivals_ratio
