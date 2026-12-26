import BamdpOwnWhole

/-!
# A reading of `BamdpOwnWhole`

The theorems hold, and a body with something to learn meets them (`lean`, `lean_agent`): one act, two worlds, two ways.

* **The loss is a mean over the worlds as well, by the agent's own prior**, and not "over the chance, for each world". For `strays` it is as said, for `whole`, `rate` and `agent` it isn't: `each_world_fails`. In `lean`, with a prior that is sure of one world, some agent goes by the equation and loses the same `x > 0` in each episode of the other world, for ever.
* **What a `Real` body does next is bounded over all places** (`near_all`): no further from nought than `√S` and `ζ √v`. So a body that goes from where it is, `next = place + speed`, isn't one (`no_steps`), with any features. The header says that the body is real, and its limits don't say this.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnWhole
namespace Checks
open OneLineMemory OneEquation OwnMoves

/-! ## Bounded moves -/

section Bounded
variable {W U Z d k : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace Z] [Fintype d] [Fintype k] {H : ℕ} {v : ℝ≥0} {M D S ζ : ℝ}

theorem near_all (Q : Real W U Z d k H v M D S ζ) (w : W) (z : (d → ℝ) × Z) : OwnForecast.len (Q.f w z) ≤ √S + ζ * √(v : ℝ) := by
  have h1 : OwnForecast.len (Q.T w *ᵥ Q.φ z) ≤ √S := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [OwnForecast.len_sq]
    refine le_trans (sum_le_sum fun i _ => ?_) (Q.size w)
    have c1 : ((Q.T w *ᵥ Q.φ z) i) ^ 2 ≤ (∑ a, Q.T w i a ^ 2) * ∑ a, Q.φ z a ^ 2 := sum_mul_sq_le_sq_mul_sq univ (fun a => Q.T w i a) (Q.φ z)
    have c2 : ∑ a, Q.φ z a ^ 2 ≤ 1 := by have := Q.short z; simpa only [dotProduct, ← sq] using this
    rw [← sq]
    refine c1.trans ((mul_le_of_le_one_right (sum_nonneg fun _ _ => sq_nonneg _) c2).trans (le_of_eq ?_))
    exact sum_congr rfl fun a _ => sq _
  have e : Q.f w z = Q.T w *ᵥ Q.φ z + (Q.f w z - Q.T w *ᵥ Q.φ z) := by abel
  rw [e]
  refine le_trans ?_ (add_le_add h1 (Q.fit w z))
  unfold OwnForecast.len; rw [WithLp.toLp_add]; exact norm_add_le _ _

/-- **No body that goes from where it is.** `g` is any speed, bounded or not in the act, that is bounded for one act. -/
theorem no_steps (Q : Real W U Z Unit k H v M D S ζ) (w : W) (z : Z) {g : (Unit → ℝ) × Z → ℝ} {c : ℝ} (hg : ∀ x, |g (x, z)| ≤ c) : ¬ ∀ x, Q.f w (x, z) = fun _ => x () + g (x, z) := fun h => by
  set r := √S + ζ * √(v : ℝ) + c + 1 with hr
  have h1 := near_all Q w (fun _ => r, z)
  have h2 : |Q.f w (fun _ => r, z) ()| ≤ OwnForecast.len (Q.f w (fun _ => r, z)) := by
    refine abs_le_of_sq_le_sq ?_ (OwnForecast.len_nonneg _)
    rw [OwnForecast.len_sq]; simp [OwnForecast.sq, dotProduct, sq]
  rw [h] at h2
  have h3 := (abs_le.1 (hg fun _ => r)).1
  have h4 := (le_abs_self _).trans h2
  rw [h] at h1
  simp only at h1 h4
  linarith
end Bounded

/-! ## One world at a time -/

section Each
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] {B : Body W U O} {G : Set (Rule (S × O) S)}

/-- One way, always. -/
def always (u : U) : ℕ → Rule S U := fun _ => ⟨fun _ => u, measurable_const⟩

lemma stays (μ : Measure (W × S)) [IsProbabilityMeasure μ] (u : U) : ∀ m, OneLineMemory.lived B μ (always u) (fun _ => keep) m = μ
  | 0 => rfl
  | m + 1 => by rw [OneLineMemory.lived, stays μ u m, kept]

lemma lacks_one (w : W) (s : S) (u : U) (m : ℕ) : lacks B (blank (Measure.dirac w) s) (always u m) = B.lack (w, u) := by
  have m1 : Measurable fun x : W × S => B.lack (x.1, u) := B.meas.comp (f := fun x : W × S => (x.1, u)) (measurable_fst.prodMk measurable_const)
  have m2 : Measurable fun w : W => (w, s) := measurable_id.prodMk measurable_const
  have h : lacks B (blank (Measure.dirac w) s) (always u m) = ∫⁻ x, B.lack (x.1, u) ∂(Measure.dirac w).map fun w => (w, s) := rfl
  rw [h, lintegral_map m1 m2]; exact lintegral_dirac' w (m1.comp m2)

/-- Nothing is left to lose, by any solution, where one way loses nothing. -/
lemma solves_nought {C : Says W S} (hC : Solves B G C) (m : ℕ) (ν : Measure (W × S)) [IsProbabilityMeasure ν] (u : Rule S U) (h : lacks B ν u = 0) : C m ν = 0 := by
  have c0 : cert B ν = 0 := le_antisymm ((iInf_le _ u).trans h.le) zero_le
  rw [hC m ν, c0, mul_zero]; exact min_eq_left zero_le

lemma says_congr (C : Says W S) (m : ℕ) {ν ν' : Measure (W × S)} [IsProbabilityMeasure ν] [IsProbabilityMeasure ν'] (h : ν = ν') : C m ν = C m ν' := by subst h; rfl

/-- Who is sure of the world `w` may go its best way for ever, and goes by the equation. -/
theorem sure_goes {w : W} {u : U} (h0 : B.lack (w, u) = 0) (s : S) (hk : keep ∈ G) {C : Says W S} (hC : Solves B G C) (z : ℕ → ℝ≥0∞) : Goes B G C z (blank (Measure.dirac w) s) (always u) (fun _ => keep) := by
  intro m
  refine ⟨hk, fun u' g _ => ?_⟩
  have e : ∀ m, OneLineMemory.lived B (blank (Measure.dirac w) s) (always u) (fun _ => keep) m = blank (Measure.dirac w) s := stays (B := B) (blank (Measure.dirac w) s) u
  have l0 : ∀ m, lacks B (blank (Measure.dirac w) s) (always u m) = 0 := fun m => (lacks_one w s u m).trans h0
  have c0 : C (m + 1) (OneLineMemory.lived B (blank (Measure.dirac w) s) (always u) (fun _ => keep) (m + 1)) = 0 :=
    (says_congr C (m + 1) (e (m + 1))).trans (solves_nought hC (m + 1) _ (always u 0) (l0 0))
  have a0 : lacks B (OneLineMemory.lived B (blank (Measure.dirac w) s) (always u) (fun _ => keep) m) (always u m) = 0 := (congrArg (fun ν => lacks B ν (always u m)) (e m)).trans (l0 m)
  refine (le_of_eq ?_).trans zero_le
  rw [a0, zero_add]; exact c0

/-- While in another world it loses the same each time. -/
theorem other_loses (w : W) (u : U) (s : S) (N : ℕ) : loses B (blank (Measure.dirac w) s) (always u) (fun _ => keep) N = N * B.lack (w, u) := by
  unfold loses
  rw [sum_congr rfl fun m _ => by rw [stays, lacks_one], sum_const, card_range, nsmul_eq_mul]
end Each

/-! ## The smallest body with something to learn -/

def table (w : Bool) : Matrix Unit Unit ℝ := fun _ _ => if w then 1 else -1
def feature (z : (Unit → ℝ) × Bool) : Unit → ℝ := fun _ => if z.2 then 1 else 0
lemma feature_meas : Measurable feature := measurable_pi_iff.2 fun _ => (Measurable.of_discrete (f := fun b : Bool => if b then (1 : ℝ) else 0)).comp measurable_snd
def leads (w : Bool) (z : (Unit → ℝ) × Bool) : Unit → ℝ := table w *ᵥ feature z
lemma drift_meas : Measurable fun q : Bool × ((Unit → ℝ) × Bool) => leads q.1 q.2 :=
  measurable_pi_iff.2 fun i => Finset.measurable_sum univ fun a _ => ((Measurable.of_discrete (f := fun b : Bool => table b i a)).comp measurable_fst).mul ((measurable_pi_apply a).comp (feature_meas.comp measurable_snd))

def does : ∀ m, Bool × (Fin m → Unit → ℝ) → Bool := fun _ p => p.1
lemma does_meas : ∀ m, Measurable (does m) := fun _ => measurable_fst

/-- Paid one if the body ends above nought. -/
noncomputable def pays (x : Bool × (Fin 1 → Unit → ℝ)) : ℝ := Set.indicator (Set.Ioi 0) 1 (x.2 0 ())
lemma pays_meas : Measurable pays := (measurable_one.indicator measurableSet_Ioi).comp (by fun_prop)

noncomputable def lives : Kernel (Bool × Bool) (Fin 1 → Unit → ℝ) := OwnMoves.lived (fun _ => 0) does_meas drift_meas 1 1
instance : IsMarkovKernel lives := by unfold lives; infer_instance
noncomputable def earned (q : Bool × Bool) : ℝ := ∫ o, pays (q.2, o) ∂lives q

lemma mid (w u : Bool) : (table w *ᵥ feature (fun _ => 0, u)) () = if u then (if w then 1 else -1) else 0 := by
  simp only [mulVec, dotProduct, univ_unique, sum_singleton, table, feature]
  cases w <;> cases u <;> simp

lemma earned_eq (w u : Bool) : earned (w, u) = (gaussianReal (if u then (if w then 1 else -1) else 0) 1).real (Set.Ioi 0) := by
  have m1 : Measurable fun o : Fin 1 → Unit → ℝ => pays (u, o) := pays_meas.comp (by fun_prop)
  have h := path_mean (fun m => chance 1 (fun q : (Bool × Bool) × (Fin m → Unit → ℝ) => leads q.1.1 (spot (fun _ => 0) does m (q.1.2, q.2))) (lived_meas (fun _ => 0) does_meas drift_meas m)) 0 (w, u) m1 (C := 1) fun o => by
    unfold pays Set.indicator; split_ifs <;> simp
  change ∫ o, pays (u, o) ∂path _ 1 (w, u) = _
  rw [h]
  have e : ∀ x : Fin 0 → Unit → ℝ, ∫ y, pays (u, more 0 (x, y)) ∂chance 1 (fun q : (Bool × Bool) × (Fin 0 → Unit → ℝ) => leads q.1.1 (spot (fun _ => 0) does 0 (q.1.2, q.2))) (lived_meas (fun _ => 0) does_meas drift_meas 0) ((w, u), x) = (gaussianReal (if u then (if w then 1 else -1) else 0) 1).real (Set.Ioi 0) := fun x => by
    rw [chance_apply]
    have e2 : (fun y : Unit → ℝ => pays (u, more 0 (x, y))) = fun y => Set.indicator (Set.Ioi 0) (1 : ℝ → ℝ) (y ()) := by
      funext y; simp [pays, more, Fin.snoc]
    rw [e2]
    have mp := measurePreserving_eval (fun i : Unit => gaussianReal ((table w *ᵥ feature (fun _ => 0, u)) i) 1) ()
    have := integral_map (μ := ball 1 (table w *ᵥ feature (fun _ => 0, u))) (φ := fun y : Unit → ℝ => y ()) (measurable_pi_apply ()).aemeasurable (f := Set.indicator (Set.Ioi 0) (1 : ℝ → ℝ)) (measurable_one.indicator measurableSet_Ioi).aestronglyMeasurable
    change ∫ y : Unit → ℝ, Set.indicator (Set.Ioi 0) (1 : ℝ → ℝ) (y ()) ∂ball 1 (table w *ᵥ feature (fun _ => 0, u)) = _
    rw [← this]
    have e3 : (ball 1 (table w *ᵥ feature (fun _ => 0, u))).map (fun y : Unit → ℝ => y ()) = gaussianReal ((table w *ᵥ feature (fun _ => 0, u)) ()) 1 := mp.map_eq
    rw [e3, mid, integral_indicator_one measurableSet_Ioi]
  simp only [e]
  simp

lemma above (m : ℝ) : (gaussianReal m 1) (Set.Ioi 0) = (gaussianReal 0 1) (Set.Ioi (-m)) := by
  have := gaussianReal_map_const_add (μ := 0) (v := 1) m
  rw [zero_add] at this
  rw [← this, Measure.map_apply (by fun_prop) measurableSet_Ioi]
  congr 1; ext x; simp [neg_lt_iff_pos_add']

/-- To try pays less in the world where it leads down. -/
lemma less : earned (false, true) < earned (false, false) := by
  rw [earned_eq, earned_eq]
  simp only [ite_true, Bool.false_eq_true, ite_false, measureReal_def, above, neg_neg]
  rw [neg_zero]
  have op : (0 : ℝ≥0∞) < gaussianReal 0 1 (Set.Ioc 0 1) := by
    have : (gaussianReal 0 1).IsOpenPosMeasure := (gaussianReal_absolutelyContinuous' 0 one_ne_zero).isOpenPosMeasure
    exact (isOpen_Ioo.measure_pos _ (Set.nonempty_Ioo.2 one_pos)).trans_le (measure_mono Set.Ioo_subset_Ioc_self)
  have e : (gaussianReal 0 1) (Set.Ioi 0) = gaussianReal 0 1 (Set.Ioc 0 1) + gaussianReal 0 1 (Set.Ioi 1) := by
    rw [← measure_union (Set.Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi, Set.Ioc_union_Ioi_eq_Ioi zero_le_one]
  rw [e, ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)]
  linarith [ENNReal.toReal_pos op.ne' (measure_ne_top _ _)]
/-- And no less in the one where it leads up. -/
lemma more_up : earned (true, false) ≤ earned (true, true) := by
  rw [earned_eq, earned_eq]
  simp only [ite_true, Bool.false_eq_true, ite_false, measureReal_def, above, neg_zero]
  exact ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono (Set.Ioi_subset_Ioi (by norm_num)))

/-- **The body**: the act is to try or not; to try leads up in one world and down in the other. -/
noncomputable def lean : Real Bool Bool Bool Unit Unit 1 1 1 1 1 0 where
  x₀ _ := 0
  act := does
  mact := does_meas
  f := leads
  mf := drift_meas
  φ := feature
  mφ := feature_meas
  short z := by simp only [feature, dotProduct, univ_unique, sum_singleton]; split_ifs <;> norm_num
  T := table
  mT _ _ := Measurable.of_discrete
  bound w _ _ := by unfold table; split_ifs <;> norm_num
  size w := by simp only [table, dotProduct, univ_unique, sum_singleton]; split_ifs <;> norm_num
  fit w z := by simp [OwnForecast.len, leads]
  R := pays
  mR := pays_meas
  R0 x := Set.indicator_nonneg (fun _ _ => zero_le_one) _
  R1 x := Set.indicator_le_self' (f := 1) (fun _ _ => zero_le_one) _
  best := id
  mbest := measurable_id
  top w u := by
    change earned (w, u) ≤ earned (w, w)
    cases w <;> cases u
    · exact le_rfl
    · exact less.le
    · exact more_up
    · exact le_rfl

/-- **All that `agent` asks can be met at once.** -/
theorem lean_agent (π : Measure Bool) [IsProbabilityMeasure π] : ∃ C : Says Bool (Mem Unit Unit), Solves lean.body (lean.menu ((1 : ℕ) : ℝ) 2) C ∧ ∃ act wr, Goes lean.body (lean.menu ((1 : ℕ) : ℝ) 2) C (fun _ => 1) (blank π (start Unit Unit ((1 : ℕ) : ℝ))) act wr :=
  let ⟨C, h1, h2, _⟩ := agent lean one_ne_zero one_pos one_pos π (z := fun _ => 1) fun _ => one_pos
  ⟨C, h1, h2⟩

/-- **For each world it is false.** -/
theorem each_world_fails {C : Says Bool (Mem Unit Unit)} (hC : Solves lean.body (lean.menu 1 2) C) (z : ℕ → ℝ≥0∞) : ∃ act wr x, 0 < x ∧ Goes lean.body (lean.menu 1 2) C z (blank (Measure.dirac true) (start Unit Unit 1)) act wr ∧
    ∀ N : ℕ, loses lean.body (blank (Measure.dirac false) (start Unit Unit 1)) act wr N = N * x := by
  refine ⟨always true, fun _ => keep, lean.body.lack (false, true), ?_, sure_goes ?_ _ (menu_ok lean 1 2).2.1 hC z, fun N => other_loses _ _ _ N⟩
  · change 0 < ENNReal.ofReal (earned (false, false) - earned (false, true))
    exact ENNReal.ofReal_pos.2 (sub_pos.2 less)
  · change ENNReal.ofReal (earned (true, true) - earned (true, true)) = 0
    simp

end Checks
end OwnWhole
end Bamdp

#print axioms Bamdp.OwnWhole.Checks.near_all
#print axioms Bamdp.OwnWhole.Checks.no_steps
#print axioms Bamdp.OwnWhole.Checks.lean_agent
#print axioms Bamdp.OwnWhole.Checks.each_world_fails
