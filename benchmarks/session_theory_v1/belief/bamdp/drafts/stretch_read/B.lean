import A
set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory Filter
open scoped ENNReal Topology
namespace Bamdp
namespace Stretch
namespace Checks
open NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian Body Delayed DelayedConstant

section Reach
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable (D : Slow s u k O)

/-- What the best place of `w` and the first kicks answer of the question `U` by themselves. -/
noncomputable def free (t0 : ℕ) (U : Matrix k k ℝ) (w : k → ℝ) : ℝ := tl D U (D.E *ᵥ w) + heard D U t0
/-- How far two worlds are from one another. -/
def gap (w' w : k → ℝ) : ℝ := ∑ i, (w' i - w i) ^ 2

/-- **The most that is left to ask**: `tr (E U)` over fair questions that the best place and the kicks answer nothing of. -/
noncomputable def best (t0 : ℕ) (w : k → ℝ) : ℝ≥0∞ := ⨆ U : Matrix k k ℝ, ⨆ _ : Fair D U ∧ free D t0 U w = 0, ENNReal.ofReal (D.E * U).trace
/-- The same, asked loosely: fair to `n` strays, answers priced at `n`, worlds nearby. -/
noncomputable def loose (t0 n : ℕ) (w : k → ℝ) : ℝ≥0∞ := ⨆ U : Matrix k k ℝ, ⨆ _ : FairTo D n U, ⨆ w' : k → ℝ, ⨆ _ : gap w' w < 1 / ((n : ℝ) + 1), ENNReal.ofReal ((D.E * U).trace - n * free D t0 U w')

variable {D} {t0 : ℕ}

lemma free_nn (U : Matrix k k ℝ) (w) : 0 ≤ free D t0 U w := add_nonneg (tl_nn _ _) (heard_nn _ _)

lemma tl_cont (y : k → ℝ) : Continuous fun U : Matrix k k ℝ => tl D U y := by unfold tl; fun_prop
lemma free_cont : Continuous fun p : Matrix k k ℝ × (k → ℝ) => free D t0 p.1 p.2 := by unfold free heard tl lot; fun_prop
lemma trace_cont : Continuous fun U : Matrix k k ℝ => (D.E * U).trace := by fun_prop
lemma size_cont : Continuous (size (k := k)) := by
  unfold size
  exact continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun j _ => (continuous_id.matrix_elem i j).pow 2

lemma fair_closed (n : ℕ) : IsClosed {U : Matrix k k ℝ | FairTo D n U} := by
  have : {U : Matrix k k ℝ | FairTo D n U} = ⋂ e : ℕ → u → ℝ, {U | asks D U 0 e n ≤ price D e n} := by ext U; simp [FairTo]
  rw [this]
  refine isClosed_iInter fun e => isClosed_le ?_ continuous_const
  unfold asks; exact continuous_finsetSum _ fun t _ => tl_cont _

lemma size_compact (R : ℝ) : IsCompact {U : Matrix k k ℝ | size U ≤ R} := by
  have h1 : IsCompact (Set.univ.pi fun _ : k => Set.univ.pi fun _ : k => Set.Icc (-(1 + R)) (1 + R)) := isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc
  refine IsCompact.of_isClosed_subset h1 (isClosed_le size_cont continuous_const) fun U hU => ?_
  intro i _ j _
  have h2 : U i j ^ 2 ≤ R := by
    refine le_trans ?_ (show size U ≤ R from hU)
    exact (single_le_sum (f := fun j => U i j ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)).trans (single_le_sum (f := fun i => ∑ j, U i j ^ 2) (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ i))
  constructor <;> nlinarith [sq_nonneg (U i j - 1), sq_nonneg (U i j + 1)]

lemma trace_size (U : Matrix k k ℝ) : (D.E * U).trace ≤ size D.E + size U := by
  have e : size U = ∑ i, ∑ j, U j i ^ 2 := by rw [size, sum_comm]
  rw [e, size, trace, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  rw [diag_apply, Matrix.mul_apply, ← sum_add_distrib]
  exact sum_le_sum fun j _ => by nlinarith [sq_nonneg (D.E i j - U j i), sq_nonneg (D.E i j), sq_nonneg (U j i)]

lemma loose_meas (n : ℕ) : Measurable (loose D t0 n) := by
  refine measurable_of_Ioi fun a => IsOpen.measurableSet ?_
  have : loose D t0 n ⁻¹' Set.Ioi a = ⋃ U : Matrix k k ℝ, ⋃ _ : FairTo D n U, ⋃ w' : k → ℝ, ⋃ _ : a < ENNReal.ofReal ((D.E * U).trace - n * free D t0 U w'), {w | gap w' w < 1 / ((n : ℝ) + 1)} := by
    ext w; simp only [Set.mem_preimage, Set.mem_Ioi, loose, lt_iSup_iff, Set.mem_iUnion, Set.mem_ofPred_eq, exists_prop]
    constructor
    · rintro ⟨U, hU, w', hw, h⟩; exact ⟨U, hU, w', h, hw⟩
    · rintro ⟨U, hU, w', h, hw⟩; exact ⟨U, hU, w', hw, h⟩
  rw [this]
  refine isOpen_iUnion fun U => isOpen_iUnion fun _ => isOpen_iUnion fun w' => isOpen_iUnion fun _ => isOpen_lt ?_ continuous_const
  unfold gap; fun_prop

lemma loose_anti (w : k → ℝ) : Antitone fun n => loose D t0 n w := fun m n h => by
  refine iSup_le fun U => iSup_le fun hU => iSup_le fun w' => iSup_le fun hw => ?_
  have hm : (m : ℝ) ≤ n := by exact_mod_cast h
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (le_iSup_of_le U (le_iSup_of_le (hU.mono h) (le_iSup_of_le w' (le_iSup_of_le (hw.trans_le ?_) le_rfl))))
  · have := mul_le_mul_of_nonneg_right hm (free_nn (D := D) (t0 := t0) U w'); linarith
  · gcongr

lemma best_loose (n : ℕ) (w : k → ℝ) : best D t0 w ≤ loose D t0 n w := by
  refine iSup_le fun U => iSup_le fun hU => le_iSup_of_le U (le_iSup_of_le (hU.1 n) (le_iSup_of_le w (le_iSup_of_le ?_ ?_)))
  · have : gap w w = 0 := by simp [gap]
    rw [this]; positivity
  · rw [hU.2, mul_zero, sub_zero]

variable {V : Matrix s s ℝ} {ρ : ℝ}

/-- Loose questions are bounded too. -/
lemma loose_most [Nonempty k] (H : Calms D V ρ) : ∃ (n : ℕ) (B : ℝ), 0 ≤ B ∧ ∀ w, loose D t0 n w ≤ ENNReal.ofReal B := by
  obtain ⟨n, R, R0, hR⟩ := fair_size H
  refine ⟨n, size D.E + R, add_nonneg (size_nn _) R0, fun w => iSup_le fun U => iSup_le fun hU => iSup_le fun w' => iSup_le fun _ => ENNReal.ofReal_le_ofReal ?_⟩
  have := trace_size (D := D) U; have := hR U hU
  have := mul_nonneg (Nat.cast_nonneg n) (free_nn (D := D) (t0 := t0) U w'); linarith

/-- Questions asked ever less loosely have one among their limits that is asked in full. -/
lemma loose_sub [Nonempty k] (H : Calms D V ρ) (w : k → ℝ) {c : ℝ} (c0 : 0 ≤ c) (U : ℕ → Matrix k k ℝ) (w' : ℕ → k → ℝ) (hU : ∀ n, FairTo D n (U n)) (hw : ∀ n, gap (w' n) w < 1 / ((n : ℝ) + 1))
    (pos : ∀ n, c < (D.E * U n).trace - n * free D t0 (U n) (w' n)) : ∃ X, (Fair D X ∧ free D t0 X w = 0) ∧ c ≤ (D.E * X).trace := by
  obtain ⟨n₁, R, R0, hR⟩ := fair_size H
  have fc : FirstCountableTopology (Matrix k k ℝ) := inferInstanceAs (FirstCountableTopology (k → k → ℝ))
  have sz : ∀ n, U (n + (n₁ + 1)) ∈ {U : Matrix k k ℝ | size U ≤ R} := fun n => hR _ ((hU _).mono (by omega))
  obtain ⟨X, -, φ, up, lim⟩ := (size_compact R).tendsto_subseq sz
  obtain ⟨ψ, hψ⟩ : ∃ ψ : ℕ → ℕ, ψ = fun n => φ n + (n₁ + 1) := ⟨_, rfl⟩
  have up' : Tendsto ψ atTop atTop := by rw [hψ]; exact tendsto_atTop_mono (fun n => Nat.le_add_right (φ n) (n₁ + 1)) up.tendsto_atTop
  have p0 : ∀ n, 0 < ψ n := fun n => by rw [hψ]; exact Nat.succ_pos _
  have sψ : ∀ n, size (U (ψ n)) ≤ R := fun n => by rw [hψ]; exact sz (φ n)
  have lU : Tendsto (fun n => U (ψ n)) atTop (𝓝 X) := by rw [hψ]; exact lim
  clear hψ lim up sz hR
  have g0 : Tendsto (fun n => gap (w' (ψ n)) w) atTop (𝓝 0) :=
    squeeze_zero (fun n => sum_nonneg fun _ _ => sq_nonneg _) (fun n => (hw _).le) ((tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).comp up')
  have lw : Tendsto (fun n => w' (ψ n)) atTop (𝓝 w) := by
    refine tendsto_pi_nhds.2 fun i => ?_
    have h1 : Tendsto (fun n => (w' (ψ n) i - w i) ^ 2) atTop (𝓝 0) := squeeze_zero (fun _ => sq_nonneg _) (fun n => single_le_sum (f := fun i => (w' (ψ n) i - w i) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)) g0
    have h2 : Tendsto (fun n => |w' (ψ n) i - w i|) atTop (𝓝 0) := by
      have := h1.sqrt; simpa [Real.sqrt_sq_eq_abs] using this
    have h4 := ((tendsto_zero_iff_abs_tendsto_zero _).2 h2).add_const (w i)
    simpa using h4
  have fX : Fair D X := fun m => (fair_closed m).mem_of_tendsto lU ((up'.eventually (eventually_ge_atTop m)).mono fun n hn => (hU _).mono hn)
  have tX : Tendsto (fun n => (D.E * U (ψ n)).trace) atTop (𝓝 (D.E * X).trace) := (trace_cont (D := D)).continuousAt.tendsto.comp lU
  have pX : Tendsto (fun n => free D t0 (U (ψ n)) (w' (ψ n))) atTop (𝓝 (free D t0 X w)) := (free_cont (D := D) (t0 := t0)).continuousAt.tendsto.comp (lU.prodMk_nhds lw)
  have bd : ∀ n, free D t0 (U (ψ n)) (w' (ψ n)) ≤ (size D.E + R) * (1 / (ψ n : ℝ)) := fun n => by
    have h1 := pos (ψ n); have h2 := trace_size (D := D) (U (ψ n)); have h3 := sψ n
    have : (0 : ℝ) < (ψ n : ℝ) := by exact_mod_cast p0 n
    rw [mul_one_div, le_div_iff₀ this]; linarith
  refine ⟨X, ⟨fX, le_antisymm (le_of_tendsto_of_tendsto' pX ?_ bd) (free_nn _ _)⟩, ge_of_tendsto' tX fun n => ?_⟩
  · have := ((tendsto_one_div_atTop_nhds_zero_nat (𝕜 := ℝ)).comp up').const_mul (size D.E + R)
    rwa [mul_zero] at this
  · have h1 := pos (ψ n); have := mul_nonneg (Nat.cast_nonneg (ψ n)) (free_nn (D := D) (t0 := t0) (U (ψ n)) (w' (ψ n)))
    linarith

/-- **What is asked loosely comes down to what is asked.** -/
theorem loose_lim [Nonempty k] (H : Calms D V ρ) (w : k → ℝ) : ⨅ n, loose D t0 n w = best D t0 w := by
  refine le_antisymm (le_of_forall_lt fun a ha => ?_) (le_iInf fun n => best_loose n w)
  obtain ⟨a', ha', haa⟩ := exists_between ha
  have ex : ∀ n, ∃ (U : Matrix k k ℝ) (w' : k → ℝ), FairTo D n U ∧ gap w' w < 1 / ((n : ℝ) + 1) ∧ a' < ENNReal.ofReal ((D.E * U).trace - n * free D t0 U w') := fun n => by
    have h1 := haa.trans_le (iInf_le _ n)
    simp only [loose, lt_iSup_iff, exists_prop] at h1
    obtain ⟨U, hU, w', hw, h⟩ := h1; exact ⟨U, w', hU, hw, h⟩
  choose U w' hU hw hv using ex
  have af : a' ≠ ⊤ := (haa.trans_le le_top).ne
  obtain ⟨X, hX, tr⟩ := loose_sub H w ENNReal.toReal_nonneg U w' hU hw fun n => by
    rw [← ENNReal.ofReal_lt_ofReal_iff_of_nonneg ENNReal.toReal_nonneg, ENNReal.ofReal_toReal af]; exact hv n
  refine ha'.trans_le ((ENNReal.ofReal_toReal af).symm.le.trans ((ENNReal.ofReal_le_ofReal tr).trans ?_))
  exact le_iSup_of_le X (le_iSup_of_le hX le_rfl)

lemma best_meas [Nonempty k] (H : Calms D V ρ) : Measurable (best D t0) := by
  have : best D t0 = fun w => ⨅ n, loose D t0 n w := funext fun w => (loose_lim H w).symm
  rw [this]; exact Measurable.iInf fun n => loose_meas n

/-- So in the mean over worlds. -/
theorem loose_mean [Nonempty k] (H : Calms D V ρ) (h : St k) : Tendsto (fun n => ∫⁻ w, bel h w * loose D t0 n w) atTop (𝓝 (∫⁻ w, bel h w * best D t0 w)) := by
  obtain ⟨n₀, B, B0, hB⟩ := loose_most (t0 := t0) H
  have shift : Tendsto (fun n => ∫⁻ w, bel h w * loose D t0 (n + n₀) w) atTop (𝓝 (∫⁻ w, bel h w * best D t0 w)) := by
    refine lintegral_tendsto_of_tendsto_of_antitone (fun n => ((bel_meas h).mul (loose_meas _)).aemeasurable) (ae_of_all _ fun w m n hmn => mul_le_mul_right (loose_anti w (by omega)) _) ?_ (ae_of_all _ fun w => ?_)
    · refine ne_top_of_le_ne_top (b := ENNReal.ofReal B) ENNReal.ofReal_ne_top ?_
      calc _ ≤ ∫⁻ w, bel h w * ENNReal.ofReal B := lintegral_mono fun w => mul_le_mul_right ((loose_anti w (by omega)).trans (hB w)) _
        _ = _ := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
    · have h1 := tendsto_atTop_iInf (loose_anti (D := D) (t0 := t0) w)
      rw [loose_lim H w] at h1
      exact ENNReal.Tendsto.const_mul (h1.comp (tendsto_add_atTop_nat n₀)) (Or.inr (by rw [bel]; exact ENNReal.ofReal_ne_top))
  exact (tendsto_add_atTop_iff_nat n₀).1 shift
end Reach
end Checks
end Stretch
end Bamdp
