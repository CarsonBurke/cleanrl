import BamdpByDone

/-!
# One line over the record: what a way loses now, and what isn't known after it, times the episodes done

The body in episodes and the exact normal belief of `PricedEpisodes`. The moves are known, with the chances of their courses; what is hidden is what the acts pay. No draws, no imagined worlds. All losses are in the mean over the belief at the start: `V` for the agent here, `V'` for any other that acts on its record.

`cert h` is what an episode loses by the way that is best on the record `h`. `ahead d X h` is what the best plan from `h` loses: `d` episodes, each by the best way for its record, and then `X` by the mean with nothing told in them.

**The agent** (`Lives`). After `m` episodes it lives the way with the least of: what it loses now, and `ahead (δ m) (m + 1)` in the mean over the records it leads to. It chooses anew each episode. It isn't told how long it lives. With `δ = 0` this is ONE ASK, `lacks + (m + 1) · (mean of cert after)`; by `lacks_is` and `cert_or_top` that is the most of `pay now + (m + 1) · (mean of the best pay by the next mean)`.

**1. What holds in every body**: any ways, corners, courses by chance, beliefs.
* `twice`: one ask loses at most twice what it doesn't know, summed over its life. Giving is paid by not knowing.
* `one_line`: and at most `ahead 1 1 + Σ_{m ≤ N} (2 / m) · ahead 1 m`, all taken at the START. `from_here`: the same for any depth, and from any record on the way.
* The reason is `ahead_next`: a plan made at the start would lose no more if it were begun later, with more on record. That uses that the order of what is told doesn't matter (`next_swap`), and that a way means the same at every record.
* `one_within`, `near_within`: so if the plans it uses are within `K` of `V' N` at each length up to `N`, then `V ≤ K (1 + 2 (1 + log N)) V'`. `by_root`: where they lose `a √m`, no log.

**2. How far it has to plan.**
* `one_ask_fails`: one ask is NOT near the best in every body, not with a log either. To stay, paid nothing, or to go, paid the hidden number and told it through a noise of size `t³`; going seems to lose 1. In `t ^ 12` episodes one ask never goes, and loses `least > 0` in each. Going `t ^ 10` times and then living by the mean loses `3 t ^ 10`. One answer hardly ever turns the choice, so it isn't worth its cost; many would, and one ask never counts many.
* `leaves`: at the start the bound of 1 says nothing for one ask where any single ask leaves something unknown: with finitely many ways, or where an episode may come to nothing by chance. There it may be used only from a later record.
* `near_any`: planning as far ahead as it has lived, `m + 1` episodes after `m`, it is within `2 (1 + 3 (1 + log N))` of ANY agent in every body with finitely many ways; with more, `ahead` must be measurable and a nearly least way must exist. No bend and no `κ`. `finitely_many`: with finitely many ways there is such an agent, one for all beliefs and lengths, with nothing assumed but that the best pay can be measured.

What it does not say.
* `near_any` is wide because all the work is in the plan: `ahead m` is the best plan over all it may be told in `m` episodes, a tree. What is shown is only that not knowing how long it lives, and choosing anew each episode, cost a log at most. It is no cheap agent. How any of these plans is computed isn't treated; one ask alone is a single step.
* What depth is enough in a given body isn't shown. By hand: in the body of `one_ask_fails` no fixed depth is.
* No constant `K` for one ask is worked out for any body here. Bodies where one ask is near the best are in `ByDone`, by another way; and by pricing at each record it is worked out with no log (`line_direct`, and `chain_line` in the linear chain, in the review).
* The log isn't the price of not being told `N`: best plans one after another, each until the allowed loss has doubled, lose at most 4 times any agent (`four` in `review/untilwrong/UntilWrongOneLine.lean`, finitely many ways). For the line itself the log is real (by hand and computed, a ladder of hidden numbers). `2` and `3` are not the least.
* With infinitely many ways it is assumed that `ahead` can be measured (for one ask, only `cert`), and that there is an agent within one part in `(m + 1) / e` of the least.
* Moves and their chances are known at the start. The others choose among the same ways and hold them through an episode. The chance of an answer is normal, its size known.
* Not new in kind: one ask is the knowledge gradient with the acts left, there; that it stops too soon where one answer can't turn the choice is known of it too (Frazier and Powell 2010; Ryzhov, Powell and Frazier 2012, eq. 14, https://people.orie.cornell.edu/pfrazier/pub/onlineKG.pdf).
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLine
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone

/-! ### The order of what is told doesn't matter -/

section Order
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) {F : (k → ℝ) → H → ℝ≥0∞} {f g : H → ℝ≥0∞} {top : (k → ℝ) → ℝ}

/-- Two records by which the same is believed. -/
def Same (h h' : H) : Prop := M.C h = M.C h' ∧ M.mean h = M.mean h'

lemma Same.bel {h h' : H} (s : Same M h h') : M.bel h = M.bel h' := by funext w; rw [Mind.bel, Mind.bel, s.1, s.2]

lemma Same.nx {h h' : H} (s : Same M h h') (z y) : Same M (M.nx h z y) (M.nx h' z y) := ⟨by rw [M.C_nx, M.C_nx, s.1], by rw [M.mean_nx, M.mean_nx, s.1, s.2]⟩

/-- What is known times the mean: an answer adds to it. -/
lemma info (hY : 0 < Y) (h : H) (z y) : (M.C (M.nx h z y))⁻¹ *ᵥ M.mean (M.nx h z y) = (M.C h)⁻¹ *ᵥ M.mean h + (y * (Y ^ 2)⁻¹) • z := by
  have v0 : 0 < Y ^ 2 := by positivity
  have s0 : 0 < Y ^ 2 + z ⬝ᵥ M.C h *ᵥ z := Belief.spread_pos (φ := z) v0 (M.pos h)
  have e1 : (M.C h)⁻¹ *ᵥ (M.C h *ᵥ z) = z := (undo (M.pos h) z).2
  have e2 : ((M.C h)⁻¹ + (Y ^ 2)⁻¹ • vecMulVec z z) *ᵥ Belief.gain (Y ^ 2) (M.C h) z = (Y ^ 2)⁻¹ • z := by
    rw [Belief.gain, Belief.spread, mulVec_smul, add_mulVec, e1, smul_mulVec, vecMulVec_mulVec]
    ext i
    simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    field_simp
  rw [M.C_nx, M.mean_nx, Belief.stepP_inv v0 (M.pos h), mulVec_add, mulVec_smul, e2, add_mulVec, smul_mulVec, vecMulVec_mulVec]
  ext i
  simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  ring

lemma known_inj {h h' : H} (e : (M.C h)⁻¹ = (M.C h')⁻¹) (e' : (M.C h)⁻¹ *ᵥ M.mean h = (M.C h')⁻¹ *ᵥ M.mean h') : Same M h h' := by
  have c : M.C h = M.C h' := by
    have := congrArg (·⁻¹) e
    simpa only [nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (M.pos _).isUnit)] using this
  refine ⟨c, ?_⟩
  have := congrArg (M.C h *ᵥ ·) e'
  rwa [(undo (M.pos h) _).1, c, (undo (M.pos h') _).1] at this

lemma nx_swap (hY : 0 < Y) (h : H) (z x a b) : Same M (M.nx (M.nx h z a) x b) (M.nx (M.nx h x b) z a) := by
  have v0 : 0 < Y ^ 2 := by positivity
  refine known_inj M ?_ ?_
  · have e : ∀ (h : H) z y, (M.C (M.nx h z y))⁻¹ = (M.C h)⁻¹ + (Y ^ 2)⁻¹ • vecMulVec z z := fun h z y => by rw [M.C_nx, Belief.stepP_inv v0 (M.pos h)]
    rw [e, e, e, e]; abel
  · rw [info M hY, info M hY, info M hY, info M hY]; abel

/-- It hangs on what is believed, not on how that came. -/
def Level (F : (k → ℝ) → H → ℝ≥0∞) : Prop := ∀ w h h', Same M h h' → F w h = F w h'

/-- One act with the key `z`, and then `F`. -/
noncomputable def asks (z : k → ℝ) (F : (k → ℝ) → H → ℝ≥0∞) (w : k → ℝ) (h : H) : ℝ≥0∞ := ∫⁻ y, nrm Y (z ⬝ᵥ w) y * F w (M.nx h z y)

lemma asks_level (z) (hl : Level M F) : Level M (asks M z F) := fun w h h' s => lintegral_congr fun y => by rw [hl w _ _ (s.nx M z y)]

lemma tell_level (hl : Level M F) (u o l) : Level M (B.tell M F u o l) := by
  induction l with
  | zero => exact hl
  | succ l ih => exact asks_level M _ ih

lemma asks_swap (hY : 0 < Y) (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) (hl : Level M F) (z x w h) : asks M z (asks M x F) w h = asks M x (asks M z F) w h := by
  have m2 : ∀ z x, Measurable fun p : ℝ × ℝ => F w (M.nx (M.nx h z p.1) x p.2) := fun z x =>
    hF.comp (measurable_const.prodMk (M.mnx.comp ((((M.nx_meas z h).comp measurable_fst)).prodMk (measurable_const.prodMk measurable_snd))))
  have m1 : ∀ z x a, Measurable fun b => F w (M.nx (M.nx h z a) x b) := fun z x a => (m2 z x).comp (measurable_const.prodMk measurable_id)
  have e : ∀ z x, asks M z (asks M x F) w h = ∫⁻ a, ∫⁻ b, nrm Y (z ⬝ᵥ w) a * (nrm Y (x ⬝ᵥ w) b * F w (M.nx (M.nx h z a) x b)) := fun z x =>
    lintegral_congr fun a => (lintegral_const_mul _ ((nrm_meas _).mul (m1 z x a))).symm
  rw [e, e, lintegral_lintegral_swap (((nrm_meas _).comp measurable_fst).mul (((nrm_meas _).comp measurable_snd).mul (m2 z x))).aemeasurable]
  exact lintegral_congr fun b => lintegral_congr fun a => by rw [hl w _ _ (nx_swap M hY h z x a b), mul_left_comm]

lemma asks_meas (z) (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) : Measurable fun p : (k → ℝ) × H => asks M z F p.1 p.2 := by
  refine Measurable.lintegral_prod_right' (f := fun q : ((k → ℝ) × H) × ℝ => nrm Y (z ⬝ᵥ q.1.1) q.2 * F q.1.1 (M.nx q.1.2 z q.2)) ?_
  exact (meas_normal (meas_dot measurable_const measurable_fst.fst) measurable_const measurable_snd).ennreal_ofReal.mul
    (hF.comp (measurable_fst.fst.prodMk (M.mnx.comp (measurable_fst.snd.prodMk (measurable_const.prodMk measurable_snd)))))

lemma asks_tell (hY : 0 < Y) (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) (hl : Level M F) (z u o l) : ∀ w h, asks M z (B.tell M F u o l) w h = B.tell M (asks M z F) u o l w h := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih =>
    intro w h
    calc _ = asks M (B.key l u o) (asks M z (B.tell M F u o l)) w h := asks_swap M hY (B.tell_at M hF u o l) (tell_level B M hl u o l) z _ w h
      _ = _ := lintegral_congr fun y => by rw [ih]

/-- **Two episodes may be told in either order**, in a given world and on given courses. -/
lemma tell_swap (hY : 0 < Y) (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) (hl : Level M F) (u o l u' o' l') : ∀ w h, B.tell M (B.tell M F u' o' l') u o l w h = B.tell M (B.tell M F u o l) u' o' l' w h := by
  induction l' with
  | zero => exact fun _ _ => rfl
  | succ l' ih =>
    intro w h
    calc _ = asks M (B.key l' u' o') (B.tell M (B.tell M F u' o' l') u o l) w h := (asks_tell B M hY (B.tell_at M hF u' o' l') (tell_level B M hl u' o' l') _ u o l w h).symm
      _ = _ := lintegral_congr fun y => by rw [ih]
end Order

/-! ### What comes of an episode, by the record alone -/

section Next
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) {F : (k → ℝ) → H → ℝ≥0∞} {f g : H → ℝ≥0∞} {top : (k → ℝ) → ℝ}

/-- The mean of `f` over the records that an episode by `u` leads to from `h`. -/
noncomputable def next (f : H → ℝ≥0∞) (h : H) (u : U) : ℝ≥0∞ := after B M (fun _ h' => f h') h u

/-- What hangs on the world, in the mean at a record. -/
noncomputable def mean (F : (k → ℝ) → H → ℝ≥0∞) (h : H) : ℝ≥0∞ := ∫⁻ w, M.bel h w * F w h

lemma bel_joint : Measurable fun p : (k → ℝ) × H => M.bel p.2 p.1 := by
  have m1 : Measurable fun p : (k → ℝ) × H => (M.C p.2)⁻¹ := (meas_inv M.mC).comp measurable_snd
  have m2 : Measurable fun p : (k → ℝ) × H => (M.C p.2).det := (meas_det M.mC).comp measurable_snd
  have m3 : Measurable fun p : (k → ℝ) × H => p.1 - M.mean p.2 := measurable_fst.sub (M.mmean.comp measurable_snd)
  have m4 : Measurable fun p : (k → ℝ) × H => Belief.energy (M.C p.2) (M.mean p.2) p.1 := meas_dot m3 (meas_mulVec m1 m3)
  unfold Mind.bel Belief.normalVec
  fun_prop

lemma mean_meas (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) : Measurable (mean M F) :=
  Measurable.lintegral_prod_left' (f := fun p : (k → ℝ) × H => M.bel p.2 p.1 * F p.1 p.2) ((bel_joint M).mul hF)

lemma snd_meas (hf : Measurable f) : Measurable fun p : (k → ℝ) × H => f p.2 := hf.comp measurable_snd

lemma bel_const (h : H) (c : ℝ≥0∞) : ∫⁻ w, M.bel h w * c = c := by rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]

/-- **What comes in the mean by what will be believed then is what comes in the mean by what is believed now.** -/
lemma next_mean (hY : 0 < Y) (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) (h u) : next B M (mean M F) h u = after B M F h u :=
  le_antisymm (after_mono B M hY (snd_meas (mean_meas M hF)) hF h u fun h' => (bel_const M h' _).le) (after_mono B M hY hF (snd_meas (mean_meas M hF)) h u fun h' => (bel_const M h' _).ge)

lemma next_mono (h : ∀ h, f h ≤ g h) (h₀ u) : next B M f h₀ u ≤ next B M g h₀ u :=
  sum_le_sum fun o _ => mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h₀ fun h' _ => h h') _) _

lemma next_add (hf : Measurable f) (h u) : next B M (fun h => f h + g h) h u = next B M f h u + next B M g h u := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  simp only [next, after, tell_both B M (f := fun _ h => f h) (snd_meas hf), mul_add]
  rw [← sum_add_distrib]
  exact Finset.sum_congr rfl fun o _ => by rw [lintegral_add_left (f := fun w => M.bel h w * B.tell M (fun _ h => f h) u o L w h) ((M.bel_meas h).mul ((B.tell_at M (f := fun _ h => f h) (snd_meas hf) u o L).comp mh)), mul_add]

lemma tell_scale {c : ℝ≥0∞} (hc : c ≠ ⊤) (u o l) : ∀ w h, B.tell M (fun _ h => c * f h) u o l w h = c * B.tell M (fun _ h => f h) u o l w h := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih => intro w h; simp only [Body.tell, ih, mul_left_comm _ c]; exact lintegral_const_mul' _ _ hc

lemma next_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) (h u) : next B M (fun h => c * f h) h u = c * next B M f h u := by
  simp only [next, after, tell_scale B M hc, mul_left_comm _ c, mul_sum]
  exact Finset.sum_congr rfl fun o _ => by rw [lintegral_const_mul' _ _ hc, mul_left_comm]

lemma next_const (hY : 0 < Y) (c : ℝ≥0∞) (h u) : next B M (fun _ => c) h u = c := by
  simp only [next, after, tell_same B M hY, bel_const, ← sum_mul, chances, one_mul]

lemma next_sum {ι : Type*} (s : Finset ι) {f : ι → H → ℝ≥0∞} (hf : ∀ i, Measurable (f i)) (hY : 0 < Y) (h u) : next B M (fun h => ∑ i ∈ s, f i h) h u = ∑ i ∈ s, next B M (f i) h u := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using next_const B M hY 0 h u
  | insert a s ha ih => simp only [sum_insert ha]; rw [next_add B M (hf a), ih]

/-- What hangs on what is believed. -/
def Flat (f : H → ℝ≥0∞) : Prop := ∀ h h', Same M h h' → f h = f h'

lemma next_flat (hf : Flat M f) (u) : Flat M (fun h => next B M f h u) := fun h h' s => by
  simp only [next, after, s.bel M]
  exact Finset.sum_congr rfl fun o _ => congrArg _ (lintegral_congr fun w => by rw [tell_level B M (fun _ => hf) u o L w h h' s])

lemma after_meas (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) (u) : Measurable fun h => after B M F h u :=
  Finset.measurable_sum _ fun o _ => (mean_meas M (B.tell_at M hF u o L)).const_mul _

lemma next_meas (hf : Measurable f) (u) : Measurable fun h => next B M f h u := after_meas B M (snd_meas hf) u

/-- **Two episodes in either order**, in the mean. -/
lemma next_swap (hY : 0 < Y) (hf : Measurable f) (hl : Flat M f) (h u u') : next B M (fun h => next B M f h u') h u = next B M (fun h => next B M f h u) h u' := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have e : ∀ u u', next B M (fun h => next B M f h u') h u = ∑ o, ∑ o', ENNReal.ofReal (B.p u o) * (ENNReal.ofReal (B.p u' o') * ∫⁻ w, M.bel h w * B.tell M (B.tell M (fun _ h => f h) u' o' L) u o L w h) := fun u u' => by
    have m1 : ∀ o', Measurable (mean M (B.tell M (fun _ h => f h) u' o' L)) := fun o' => mean_meas M (B.tell_at M (snd_meas hf) u' o' L)
    have e1 : (fun h => next B M f h u') = fun h => ∑ o', ENNReal.ofReal (B.p u' o') * mean M (B.tell M (fun _ h => f h) u' o' L) h := rfl
    rw [e1, next_sum B M _ (fun o' => (m1 o').const_mul _) hY, sum_comm]
    refine Finset.sum_congr rfl fun o' _ => ?_
    rw [next_mul B M ENNReal.ofReal_ne_top, next_mean B M hY (B.tell_at M (snd_meas hf) u' o' L), after, mul_sum]
    exact Finset.sum_congr rfl fun o _ => mul_left_comm _ _ _
  rw [e, e, sum_comm]
  refine Finset.sum_congr rfl fun o' _ => Finset.sum_congr rfl fun o _ => ?_
  rw [mul_left_comm]
  exact congrArg _ (congrArg _ (lintegral_congr fun w => by rw [tell_swap B M hY (snd_meas hf) (fun _ => hl)]))
end Next

/-! ### What isn't known, and the line -/

section Line
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- **What isn't known**: what an episode loses in the mean by the way that is best on the record. -/
noncomputable def cert (h : H) : ℝ≥0∞ := ⨅ u, lacks B M top h u

/-- **What the best plan loses**: `d` episodes, each by the best way for its record, and `X` more by the mean with nothing told in them. -/
noncomputable def ahead : ℕ → ℝ≥0∞ → H → ℝ≥0∞
  | 0, X, h => X * cert B M top h
  | d + 1, X, h => ⨅ u, lacks B M top h u + next B M (ahead d X) h u

/-- **The line**: what the way `u` loses now, and what the best plan of `d` episodes loses after it. With `d = 0` it is `lacks + X · (mean of cert after)`. -/
noncomputable def line (d : ℕ) (X : ℝ≥0∞) (h : H) (u : U) : ℝ≥0∞ := lacks B M top h u + next B M (ahead B M top d X) h u

/-- What `n` episodes lose in the mean, by `act m h` at the record `h` after `m` episodes, from the record `h` after `m`. -/
noncomputable def lost (act : ℕ → H → U) : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, m, h => lacks B M top h (act m h) + next B M (lost act n (m + 1)) h (act m h)

/-- **The agent**: after `m` episodes the way with the least line, `m + 1` episodes by the mean at its end, or within one part in `(m + 1) / e` of the least. `δ m` is how far it plans after the episode at hand. It isn't told how long it lives. -/
def Lives (δ : ℕ → ℕ) (e : ℝ≥0) (act : ℕ → H → U) : Prop :=
  ∀ m h, line B M top (δ m) (m + 1 : ℕ) h (act m h) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ahead B M top (δ m + 1) (m + 1 : ℕ) h

variable {B M top} {act act' : ℕ → H → U} {δ : ℕ → ℕ} {e : ℝ≥0}

lemma ahead_succ (d X h) : ahead B M top (d + 1) X h = ⨅ u, line B M top d X h u := rfl

lemma lacks_mean (u) : (fun h => lacks B M top h u) = mean M fun w _ => ENNReal.ofReal (top w - B.pay w u) := rfl

lemma loss_meas (ht : Measurable top) (u) : Measurable fun w => ENNReal.ofReal (top w - B.pay w u) := (ht.sub ((meas_dot measurable_const measurable_id).sub_const _)).ennreal_ofReal

lemma lacks_meas (ht : Measurable top) (u) : Measurable fun h => lacks B M top h u := mean_meas M (F := fun w _ => ENNReal.ofReal (top w - B.pay w u)) ((loss_meas ht u).comp measurable_fst)

lemma lacks_flat (u) : Flat M fun h => lacks B M top h u := fun h h' s => by simp only [lacks, s.bel M]

lemma tell_world (hY : 0 < Y) (φ : (k → ℝ) → ℝ≥0∞) (u o l) : ∀ w h, B.tell M (fun w _ => φ w) u o l w h = φ w := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih => intro w h; simp only [Body.tell, ih, nrm]; exact nrm_times (by positivity) _ _

/-- What a given way loses is, in the mean, the same after any telling: pay is by the world. -/
lemma lacks_next (hY : 0 < Y) (ht : Measurable top) (h u a) : next B M (fun h => lacks B M top h u) h a = lacks B M top h u := by
  rw [lacks_mean, next_mean B M hY ((loss_meas ht u).comp measurable_fst), after]
  simp only [tell_world hY]
  rw [← sum_mul, chances, one_mul]; rfl

lemma cert_flat : Flat M (cert B M top) := fun h h' s => iInf_congr fun u => lacks_flat u h h' s

/-- **More on record never leaves more unknown**, in the mean. -/
lemma cert_next (hY : 0 < Y) (ht : Measurable top) (h a) : next B M (cert B M top) h a ≤ cert B M top h :=
  le_iInf fun u => (next_mono B M (fun _h => iInf_le _ u) h a).trans (lacks_next hY ht h u a).le

lemma ahead_flat (d X) : Flat M (ahead B M top d X) := by
  induction d with
  | zero => exact fun h h' s => by rw [ahead, ahead, cert_flat h h' s]
  | succ d ih => exact fun h h' s => iInf_congr fun u => congrArg₂ (· + ·) (lacks_flat u h h' s) (next_flat B M ih u h h' s)

/-- An episode by any way `a` first, and then a plan for given ways: no more in the mean than the plan at once. -/
lemma line_next (hY : 0 < Y) (ht : Measurable top) {d X} (hm : Measurable (ahead B M top d X)) (hd : ∀ h a, next B M (ahead B M top d X) h a ≤ ahead B M top d X h) (h u a) :
    next B M (fun h => line B M top d X h u) h a ≤ line B M top d X h u := by
  unfold line
  rw [next_add B M (lacks_meas ht u), lacks_next hY ht, next_swap B M hY hm (ahead_flat d X)]
  exact add_le_add le_rfl (next_mono B M (fun h => hd h a) h u)

lemma ahead_next (hY : 0 < Y) (ht : Measurable top) {X : ℝ≥0∞} (hX : X ≠ ⊤) (hm : ∀ d, Measurable (ahead B M top d X)) (d) : ∀ h a, next B M (ahead B M top d X) h a ≤ ahead B M top d X h := by
  induction d with
  | zero => exact fun h a => (next_mul B M hX h a).le.trans (mul_le_mul_right (cert_next hY ht h a) _)
  | succ d ih => exact fun h a => le_iInf fun u => (next_mono B M (fun h => iInf_le _ u) h a).trans (line_next hY ht (hm d) ih h u a)

lemma ahead_mono {X X' : ℝ≥0∞} (hX : X ≤ X') (d) : ∀ h, ahead B M top d X h ≤ ahead B M top d X' h := by
  induction d with
  | zero => exact fun h => mul_le_mul_left hX _
  | succ d ih => exact fun h => iInf_mono fun u => add_le_add le_rfl (next_mono B M ih h u)

lemma ahead_scale {c : ℝ≥0∞} (hc : c ≠ ⊤) (h1 : 1 ≤ c) (X : ℝ≥0∞) (d) : ∀ h, ahead B M top d (c * X) h ≤ c * ahead B M top d X h := by
  induction d with
  | zero => exact fun h => (mul_assoc _ _ _).le
  | succ d ih =>
    intro h
    rw [ahead, ahead, ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le h1).ne' hc]
    refine iInf_mono fun u => ?_
    rw [mul_add, ← next_mul B M hc]
    exact add_le_add (le_mul_of_one_le_left' h1) (next_mono B M ih h u)

/-- One episode more to plan is no worse than one more by the mean. -/
lemma ahead_more (hY : 0 < Y) (ht : Measurable top) {X : ℝ≥0∞} (hX : X ≠ ⊤) (d) : ∀ h, ahead B M top (d + 1) X h ≤ ahead B M top d (X + 1) h := by
  induction d with
  | zero =>
    intro h
    rw [ahead, ahead, add_mul, one_mul, add_comm, cert, ENNReal.iInf_add]
    exact iInf_mono fun u => add_le_add le_rfl ((next_mul B M hX h u).le.trans (mul_le_mul_right (cert_next hY ht h u) _))
  | succ d ih => exact fun h => iInf_mono fun u => add_le_add le_rfl (next_mono B M ih h u)

lemma ahead_far (hY : 0 < Y) (ht : Measurable top) (d) (i : ℕ) : ∀ {X : ℝ≥0∞}, X ≠ ⊤ → ∀ h, ahead B M top (d + i) X h ≤ ahead B M top d (X + i) h := by
  induction i with
  | zero => intro X _ h; simp
  | succ i ih =>
    intro X hX h
    refine (ahead_more hY ht hX (d + i) h).trans ((ih (ENNReal.add_ne_top.2 ⟨hX, ENNReal.one_ne_top⟩) h).trans (ahead_mono (le_of_eq ?_) d h))
    push_cast; ring

/-! ### What the agent loses -/

/-- Any count that falls by what is lost, but for something that never grows in the mean. -/
lemma fold (hY : 0 < Y) {T D : ℕ → H → ℝ≥0∞} (mD : ∀ m, Measurable (D m)) (hD : ∀ m h a, next B M (D m) h a ≤ D m h)
    (h2 : ∀ m h, lacks B M top h (act m h) + next B M (T (m + 1)) h (act m h) ≤ T m h + D m h) (n) : ∀ m h, lost B M top act n m h ≤ T m h + ∑ j ∈ range n, D (m + j) h := by
  induction n with
  | zero => exact fun m h => zero_le
  | succ n ih =>
    intro m h
    have m1 : Measurable fun h => ∑ j ∈ range n, D (m + 1 + j) h := Finset.measurable_sum _ fun j _ => mD _
    rw [lost]
    calc _ ≤ lacks B M top h (act m h) + next B M (fun h => (∑ j ∈ range n, D (m + 1 + j) h) + T (m + 1) h) h (act m h) := add_le_add le_rfl (next_mono B M (fun h => (ih (m + 1) h).trans (add_comm _ _).le) h _)
      _ = (lacks B M top h (act m h) + next B M (T (m + 1)) h (act m h)) + ∑ j ∈ range n, next B M (D (m + 1 + j)) h (act m h) := by
        rw [next_add B M m1, next_sum B M _ (fun j => mD _) hY]; ring
      _ ≤ (T m h + D m h) + ∑ j ∈ range n, D (m + 1 + j) h := add_le_add (h2 m h) (sum_le_sum fun j _ => hD _ h _)
      _ = _ := by rw [sum_range_succ', add_zero, add_assoc, add_comm (D m h)]; simp only [add_assoc, add_comm 1]

/-- The factor of the log: `2 + r` for a plan that grows by at most `r` with each episode, if the least is found. -/
noncomputable def rate (r : ℕ) (e : ℝ≥0) : ℝ≥0 := (2 + r) + e + (2 + r) * e

lemma rate_ok (r : ℕ) (e : ℝ≥0) {i : ℝ≥0∞} (hi : i ≤ 1) : (1 + (2 + r) * i) * (1 + e * i) ≤ 1 + rate r e * i := by
  have : (1 + (2 + r) * i) * (1 + e * i) = 1 + ((2 + r) + e + (2 + r) * e * i) * i := by ring
  rw [this, rate]; push_cast
  exact add_le_add le_rfl (mul_le_mul_left (add_le_add le_rfl (mul_le_of_le_one_right' hi)) _)

/-- **One step**: the line at `m` pays the episode, and the line at `m + 1`. -/
lemma step (hY : 0 < Y) (ht : Measurable top) {r : ℕ} (hδ : ∀ m, δ m ≤ δ (m + 1) ∧ δ (m + 1) ≤ δ m + r) (hl : Lives B M top δ e act) (m h) :
    lacks B M top h (act m h) + next B M (ahead B M top (δ (m + 1) + 1) (m + 1 + 1 : ℕ)) h (act m h) ≤
      ahead B M top (δ m + 1) (m + 1 : ℕ) h + rate r e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ahead B M top (δ m + 1) (m + 1 : ℕ) h := by
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have X0 : X ≠ 0 := by simp [hX]
  have Xt : X ≠ ⊤ := ENNReal.natCast_ne_top _
  have i1 : X⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (by rw [hX]; exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))
  have ct : 1 + (2 + r) * X⁻¹ ≠ ⊤ := by finiteness
  have h1 : ∀ h', ahead B M top (δ (m + 1) + 1) (m + 1 + 1 : ℕ) h' ≤ (1 + (2 + r) * X⁻¹) * ahead B M top (δ m) X h' := fun h' => by
    obtain ⟨d1, d2⟩ := hδ m
    have e1 : δ (m + 1) + 1 = δ m + (δ (m + 1) + 1 - δ m) := by omega
    rw [e1]
    refine (ahead_far hY ht _ _ (ENNReal.natCast_ne_top _) h').trans (le_trans (ahead_mono ?_ _ h') (ahead_scale ct le_self_add X _ h'))
    rw [add_mul, one_mul, mul_assoc, ENNReal.inv_mul_cancel X0 Xt, mul_one, hX]
    exact_mod_cast (by omega : m + 1 + 1 + (δ (m + 1) + 1 - δ m) ≤ m + 1 + (2 + r))
  calc _ ≤ lacks B M top h (act m h) + (1 + (2 + r) * X⁻¹) * next B M (ahead B M top (δ m) X) h (act m h) := add_le_add le_rfl ((next_mono B M h1 h _).trans (next_mul B M ct h _).le)
    _ ≤ (1 + (2 + r) * X⁻¹) * line B M top (δ m) X h (act m h) := by rw [line, mul_add]; exact add_le_add (le_mul_of_one_le_left' le_self_add) le_rfl
    _ ≤ (1 + (2 + r) * X⁻¹) * ((1 + e * X⁻¹) * ahead B M top (δ m + 1) X h) := mul_le_mul_right (hl m h) _
    _ ≤ (1 + rate r e * X⁻¹) * ahead B M top (δ m + 1) X h := by rw [← mul_assoc]; exact mul_le_mul_left (rate_ok r e i1) _
    _ = _ := by rw [add_mul, one_mul]
end Line

section Main
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act act' : ℕ → H → U} {δ : ℕ → ℕ} {e : ℝ≥0} {r N : ℕ}

/-- **By the record it starts from.** The agent, `N` episodes from a record `h` it has after `s`, loses no more than the best plans from `h` do: that for `s + 1` episodes more, and over each length `m` one part in `m` of that for `m`. Any body, any chance, any belief.
The plans are priced at `h` alone. -/
theorem from_here (hY : 0 < Y) (ht : Measurable top) (hW : ∀ d (X : ℕ), Measurable (ahead B M top d X)) (hδ : ∀ m, δ m ≤ δ (m + 1) ∧ δ (m + 1) ≤ δ m + r) (hl : Lives B M top δ e act) (N s h) :
    lost B M top act N s h ≤ ahead B M top (δ s + 1) (s + 1 : ℕ) h + ∑ j ∈ range N, rate r e * ((s + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * ahead B M top (δ (s + j) + 1) (s + j + 1 : ℕ) h := by
  have ct : ∀ m : ℕ, (rate r e : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := fun m => ENNReal.mul_ne_top ENNReal.coe_ne_top (ENNReal.inv_ne_top.2 (by exact_mod_cast Nat.succ_ne_zero m))
  exact fold hY (T := fun m => ahead B M top (δ m + 1) (m + 1 : ℕ)) (D := fun m h => rate r e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ahead B M top (δ m + 1) (m + 1 : ℕ) h) (fun m => (hW _ _).const_mul _)
    (fun m h a => (next_mul B M (ct m) h a).le.trans (mul_le_mul_right (ahead_next hY ht (ENNReal.natCast_ne_top _) (fun d => hW d _) _ h a) _)) (step hY ht hδ hl) N s h

/-- One choice for each length, each the best. -/
lemma pick [Nonempty U] {Q : ℕ → U → ℝ≥0∞} {V : ℝ≥0∞} (n) : ∀ {A : ℝ≥0∞}, (∀ v : ℕ → U, V ≤ A + ∑ j ∈ range n, Q j (v j)) → V ≤ A + ∑ j ∈ range n, ⨅ u, Q j u := by
  induction n with
  | zero => intro A h; simpa using h fun _ => Classical.arbitrary U
  | succ n ih =>
    intro A h
    have h1 : ∀ u, V ≤ (A + ∑ j ∈ range n, ⨅ u, Q j u) + Q n u := fun u => by
      have := ih (A := A + Q n u) fun v => by
        have := h fun j => if j = n then u else v j
        rw [sum_range_succ, ite_eq_left rfl, Finset.sum_congr rfl fun j hj => by rw [ite_eq_right (mem_range.1 hj).ne]] at this
        exact this.trans (le_of_eq (by ring))
      exact this.trans (le_of_eq (by ring))
    rw [sum_range_succ, ← add_assoc, ENNReal.add_iInf]
    exact le_iInf h1

/-- What isn't known can be measured where the mean's own way can. -/
lemma cert_meas (ht : Measurable top) {b : H → U} (hb : Measurable b) (h : ∀ h u, lacks B M top h (b h) ≤ lacks B M top h u) : Measurable (cert B M top) := by
  have e : cert B M top = fun h => lacks B M top h (b h) := funext fun h' => le_antisymm (iInf_le _ _) (le_iInf (h h'))
  rw [e]
  refine mean_meas M (F := fun w h => ENNReal.ofReal (top w - B.pay w (b h))) ?_
  exact ((ht.comp measurable_fst).sub ((meas_dot (B.keys_meas.comp (hb.comp measurable_snd)) measurable_fst).sub (B.mfare.comp (hb.comp measurable_snd)))).ennreal_ofReal

/-- **One ask** (`δ = 0`): the least of `lacks + (m + 1) · (mean of cert after)`. Here nothing is asked of the ways but that what isn't known can be measured. `ahead 1 m` is what one episode's ask and then `m` episodes by the mean lose, with nothing told in them. -/
theorem one_line (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hl : Lives B M top (fun _ => 0) e act) (N s h) :
    lost B M top act N s h ≤ ahead B M top 1 (s + 1 : ℕ) h + ∑ j ∈ range N, rate 0 e * ((s + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * ahead B M top 1 (s + j + 1 : ℕ) h := by
  have : Nonempty U := ⟨act 0 h⟩
  have c0 : ∀ m : ℕ, ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := fun m => by exact_mod_cast Nat.succ_ne_zero m
  have ct : ∀ m : ℕ, (rate 0 e : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := fun m => ENNReal.mul_ne_top ENNReal.coe_ne_top (ENNReal.inv_ne_top.2 (c0 m))
  have cz : ∀ m : ℕ, (rate 0 e : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ 0 := fun m => mul_ne_zero (by rw [rate]; positivity) (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
  have m0 : ∀ X : ℕ, Measurable (ahead B M top 0 X) := fun X => hc.const_mul _
  have n0 : ∀ (X : ℕ) h a, next B M (ahead B M top 0 X) h a ≤ ahead B M top 0 X h := fun X h a => (next_mul B M (ENNReal.natCast_ne_top _) h a).le.trans (mul_le_mul_right (cert_next hY ht h a) _)
  have key := pick (V := lost B M top act N s h) (A := ahead B M top 1 (s + 1 : ℕ) h) (Q := fun j u => rate 0 e * ((s + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * line B M top 0 (s + j + 1 : ℕ) h u) N fun v => by
    have := fold (B := B) (M := M) (top := top) (act := act) hY (T := fun m => ahead B M top 1 (m + 1 : ℕ)) (D := fun m h => rate 0 e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * line B M top 0 (m + 1 : ℕ) h (v (m - s)))
      (fun m => ((lacks_meas ht _).add (next_meas B M (m0 _) _)).const_mul _)
      (fun m h a => (next_mul B M (ct m) h a).le.trans (mul_le_mul_right (line_next hY ht (m0 _) (n0 _) h _ a) _))
      (fun m h => (step hY ht (r := 0) (fun _ => ⟨le_rfl, le_rfl⟩) hl m h).trans (add_le_add le_rfl (mul_le_mul_right (iInf_le _ _) _))) N s h
    simpa only [Nat.add_sub_cancel_left] using this
  refine key.trans (add_le_add le_rfl (sum_le_sum fun j _ => ?_))
  rw [ahead_succ, ENNReal.mul_iInf_of_ne (cz _) (ct _)]

/-- What isn't known, summed over a life. -/
noncomputable def dim (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (act : ℕ → H → U) : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, m, h => cert B M top h + next B M (dim B M top act n (m + 1)) h (act m h)

/-- **Giving is paid by not knowing**: over a whole life the agent of one ask loses at most twice what it doesn't know at each episode. -/
theorem twice (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hl : Lives B M top (fun _ => 0) 0 act) (N) : ∀ m h, lost B M top act N m h ≤ m * cert B M top h + 2 * dim B M top act N m h := by
  induction N with
  | zero => exact fun m h => zero_le
  | succ n ih =>
    intro m h
    have h1 := hl m h
    rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h1
    have h2 := h1.trans (ahead_more hY ht (ENNReal.natCast_ne_top _) 0 h)
    calc _ ≤ lacks B M top h (act m h) + next B M (fun h => (m + 1 : ℕ) * cert B M top h + 2 * dim B M top act n (m + 1) h) h (act m h) := add_le_add le_rfl (next_mono B M (ih (m + 1)) h _)
      _ = line B M top 0 (m + 1 : ℕ) h (act m h) + 2 * next B M (dim B M top act n (m + 1)) h (act m h) := by
        have e : next B M (ahead B M top 0 (m + 1 : ℕ)) h (act m h) = (m + 1 : ℕ) * next B M (cert B M top) h (act m h) := next_mul B M (ENNReal.natCast_ne_top _) h _
        rw [next_add B M (hc.const_mul _), next_mul B M (ENNReal.natCast_ne_top _), next_mul B M ENNReal.ofNat_ne_top, line, e, add_assoc]
      _ ≤ ahead B M top 0 ((m + 1 : ℕ) + 1) h + 2 * next B M (dim B M top act n (m + 1)) h (act m h) := add_le_add h2 le_rfl
      _ = _ := by rw [ahead, dim]; push_cast; ring

/-! ### Beside any agent -/

/-- What isn't known after `n` episodes by `act`. -/
noncomputable def rest (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (act : ℕ → H → U) : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, h => cert B M top h
  | n + 1, m, h => next B M (rest B M top act n (m + 1)) h (act m h)

lemma next_meas_by {f : H → ℝ≥0∞} (hf : Measurable f) {s : H → U} (hs : Measurable s) : Measurable fun h => next B M f h (s h) :=
  Finset.measurable_sum _ fun o _ => (((B.mp o).comp hs).ennreal_ofReal).mul (mean_meas M (F := fun w h => B.tell M (fun _ h => f h) (s h) o L w h) ((B.tell_meas M (f := fun _ h => f h) (snd_meas hf) o L).comp ((hs.comp measurable_snd).prodMk measurable_id)))

lemma lacks_meas_by (ht : Measurable top) {s : H → U} (hs : Measurable s) : Measurable fun h => lacks B M top h (s h) :=
  mean_meas M (F := fun w h => ENNReal.ofReal (top w - B.pay w (s h))) ((ht.comp measurable_fst).sub ((meas_dot (B.keys_meas.comp (hs.comp measurable_snd)) measurable_fst).sub (B.mfare.comp (hs.comp measurable_snd)))).ennreal_ofReal

lemma lost_meas (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (n) : ∀ m, Measurable (lost B M top act n m) := by
  induction n with
  | zero => exact fun _ => measurable_const
  | succ n ih => exact fun m => (lacks_meas_by ht (ha m)).add (next_meas_by (ih (m + 1)) (ha m))

lemma lost_mono (n) : ∀ m h, lost B M top act n m h ≤ lost B M top act (n + 1) m h := by
  induction n with
  | zero => exact fun _ _ => zero_le
  | succ n ih => exact fun m h => add_le_add le_rfl (next_mono B M (ih (m + 1)) h _)

lemma lost_mono' {n n' : ℕ} (hn : n ≤ n') (m h) : lost B M top act n m h ≤ lost B M top act n' m h := monotone_nat_of_le_succ (f := fun n => lost B M top act n m h) (fun n => lost_mono n m h) hn

lemma rest_le (hY : 0 < Y) (ht : Measurable top) (n) : ∀ m h, rest B M top act n m h ≤ cert B M top h := by
  induction n with
  | zero => exact fun _ _ => le_rfl
  | succ n ih => exact fun m h => (next_mono B M (ih (m + 1)) h _).trans (cert_next hY ht h _)

/-- What isn't known at the end is no more than what was lost on the way, spread over it. -/
lemma rest_lost (hY : 0 < Y) (ht : Measurable top) (n : ℕ) : ∀ m h, n * rest B M top act n m h ≤ lost B M top act n m h := by
  induction n with
  | zero => intro m h; simp
  | succ n ih =>
    intro m h
    have h1 : rest B M top act (n + 1) m h ≤ lacks B M top h (act m h) := (rest_le hY ht (n + 1) m h).trans (iInf_le _ _)
    rw [Nat.cast_succ, add_mul, one_mul, add_comm, lost]
    refine add_le_add h1 ?_
    rw [rest, ← next_mul B M (ENNReal.natCast_ne_top _)]
    exact next_mono B M (ih (m + 1)) h _

lemma ahead_any (ht : Measurable top) (ha : ∀ m, Measurable (act m)) {X : ℝ≥0∞} (hX : X ≠ ⊤) (n) : ∀ m h, ahead B M top n X h ≤ lost B M top act n m h + X * rest B M top act n m h := by
  induction n with
  | zero => intro m h; rw [ahead, rest, lost, zero_add]
  | succ n ih =>
    intro m h
    refine (iInf_le _ (act m h)).trans ?_
    rw [lost, rest, add_assoc, ← next_mul B M hX, ← next_add B M (lost_meas ht ha n (m + 1))]
    exact add_le_add le_rfl (next_mono B M (ih (m + 1)) h _)

/-- **The best plan of `m` episodes, and then `m` by the mean, loses at most twice what ANY agent loses in `m`.** -/
theorem ahead_twice (hY : 0 < Y) (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (n : ℕ) (m h) : ahead B M top n n h ≤ 2 * lost B M top act n m h :=
  (ahead_any ht ha (ENNReal.natCast_ne_top n) n m h).trans ((add_le_add le_rfl (rest_lost hY ht n m h)).trans (two_mul _).ge)

lemma ones_up (hN : 0 < N) : ∑ j ∈ range N, ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ ENNReal.ofReal (1 + Real.log N) := by
  have e : ∀ j : ℕ, ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ = ENNReal.ofReal ((j : ℝ) + 1)⁻¹ := fun j => by
    rw [ENNReal.ofReal_inv_of_pos (by positivity)]; congr 1
    rw [zero_add, show (j : ℝ) + 1 = ((j + 1 : ℕ) : ℝ) by push_cast; ring, ENNReal.ofReal_natCast]
  rw [Finset.sum_congr rfl fun j _ => e j, ← ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity]
  exact ENNReal.ofReal_le_ofReal (inv_sum_le hN)

/-- If the plans it uses are within `K` of what is to be reached at each length, so is the agent, but for a log. -/
lemma within {K V : ℝ≥0∞} {h : H} (hN : 0 < N) (hV : lost B M top act N 0 h ≤ ahead B M top (δ 0 + 1) (0 + 1 : ℕ) h + ∑ j ∈ range N, rate r e * ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * ahead B M top (δ (0 + j) + 1) (0 + j + 1 : ℕ) h)
    (hK : ∀ m < N, ahead B M top (δ m + 1) (m + 1 : ℕ) h ≤ K * V) : lost B M top act N 0 h ≤ K * (1 + rate r e * ENNReal.ofReal (1 + Real.log N)) * V := by
  refine hV.trans ((add_le_add (hK 0 hN) (sum_le_sum fun j hj => mul_le_mul_right (by simpa only [zero_add] using hK j (mem_range.1 hj)) _)).trans ?_)
  rw [← sum_mul, ← mul_sum]
  calc _ ≤ K * V + rate r e * ENNReal.ofReal (1 + Real.log N) * (K * V) := by gcongr; exact ones_up hN
    _ = _ := by ring
end Main

section Close
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act : ℕ → H → U} {δ : ℕ → ℕ} {e : ℝ≥0} {r N : ℕ}

/-- `lost` is what `Body.lose` counts, in the mean over what is believed at the start. -/
lemma lost_is (hY : 0 < Y) (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (N) : ∀ n ≤ N, ∀ h, ∫⁻ w, M.bel h w * B.lose M top (run act N) n w h = lost B M top act n (N - n) h := by
  intro n
  induction n with
  | zero => intro _ h; simp [Body.lose, lost]
  | succ n ih =>
    intro hn h
    have hσ : ∀ n, Measurable (run act N n) := fun n => ha _
    have e1 : N - (n + 1) + 1 = N - n := by omega
    have e2 : run act N n = act (N - (n + 1)) := by rw [run]; congr 1; omega
    rw [lose_is B M ht hσ, lost, e1, ← funext (ih (by omega)), e2]
    exact congrArg _ (next_mean B M hY (B.lose_meas M ht hσ n) h _).symm

lemma lose_run {σ : ℕ → H → U} (N) : ∀ n ≤ N, ∀ w h, B.lose M top (run (fun m => σ (N - 1 - m)) N) n w h = B.lose M top σ n w h := by
  intro n
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih =>
    intro hn w h
    have e : run (fun m => σ (N - 1 - m)) N n = σ n := by rw [run]; congr 1; omega
    rw [Body.lose, Body.lose, e, funext₂ (ih (by omega))]

/-- **The agent that plans as far ahead as it has lived is near any agent, in every body**: `m + 1` episodes planned after `m` lived. No bend, no price, nothing asked of ways, courses, belief or mean; and it isn't told how long it lives. Others may choose by the record and the episodes left as they like. -/
theorem near_any (hY : 0 < Y) (ht : Measurable top) (hW : ∀ d (X : ℕ), Measurable (ahead B M top d X)) (ha : ∀ m, Measurable (act m)) (hl : Lives B M top (fun m => m) e act)
    (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 2 * (1 + rate 1 e * ENNReal.ofReal (1 + Real.log N)) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ha N N le_rfl, e1, Nat.sub_self]
  refine within (δ := fun m => m) hN (from_here (δ := fun m => m) hY ht hW (r := 1) (fun m => ⟨Nat.le_succ m, le_rfl⟩) hl N 0 h) fun m hm => ?_
  exact (ahead_twice hY ht ha' (m + 1) 0 h).trans (mul_le_mul_right (lost_mono' hm 0 h) _)

/-- **The agent of any depth**, one ask with `δ = 0`: near any agent where its plans, priced at the start, are within `K` of that agent at each length. -/
theorem near_within (hY : 0 < Y) (ht : Measurable top) (hW : ∀ d (X : ℕ), Measurable (ahead B M top d X)) (ha : ∀ m, Measurable (act m)) (hδ : ∀ m, δ m ≤ δ (m + 1) ∧ δ (m + 1) ≤ δ m + r) (hl : Lives B M top δ e act)
    (hN : 0 < N) {σ' : ℕ → H → U} (h : H) {K : ℝ≥0∞} (hK : ∀ m < N, ahead B M top (δ m + 1) (m + 1 : ℕ) h ≤ K * ∫⁻ w, M.bel h w * B.lose M top σ' N w h) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ K * (1 + rate r e * ENNReal.ofReal (1 + Real.log N)) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  rw [lost_is hY ht ha N N le_rfl, Nat.sub_self]
  exact within (δ := δ) hN (from_here hY ht hW hδ hl N 0 h) hK

theorem one_within (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (ha : ∀ m, Measurable (act m)) (hl : Lives B M top (fun _ => 0) e act)
    (hN : 0 < N) {σ' : ℕ → H → U} (h : H) {K : ℝ≥0∞} (hK : ∀ m < N, ahead B M top 1 (m + 1 : ℕ) h ≤ K * ∫⁻ w, M.bel h w * B.lose M top σ' N w h) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ K * (1 + rate 0 e * ENNReal.ofReal (1 + Real.log N)) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  rw [lost_is hY ht ha N N le_rfl, Nat.sub_self]
  exact within (δ := fun _ => 0) hN (one_line hY ht hc hl N 0 h) hK

/-- And where a plan of its depth loses `a √m` in `m`, there is no log. -/
theorem by_root (hY : 0 < Y) (ht : Measurable top) (hW : ∀ d (X : ℕ), Measurable (ahead B M top d X)) (hδ : ∀ m, δ m ≤ δ (m + 1) ∧ δ (m + 1) ≤ δ m + r) (hl : Lives B M top δ e act)
    (h : H) {a : ℝ≥0∞} (hK : ∀ m < N, ahead B M top (δ m + 1) (m + 1 : ℕ) h ≤ a * ENNReal.ofReal √(m + 1 : ℕ)) (hN : 0 < N) :
    lost B M top act N 0 h ≤ a * (1 + 2 * rate r e * ENNReal.ofReal √N) := by
  have h1 : ∀ n : ℕ, ∑ j ∈ range n, (√(j + 1 : ℕ))⁻¹ ≤ 2 * √n := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have p : 0 < √((n + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
      have s1 := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) (n + 1))
      have s2 := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) n)
      have : (√((n + 1 : ℕ) : ℝ))⁻¹ ≤ 2 * √((n + 1 : ℕ) : ℝ) - 2 * √(n : ℝ) := by
        rw [inv_le_iff_one_le_mul₀ p]
        push_cast at s1 ⊢; push_cast at p
        nlinarith [sq_nonneg (√((n : ℝ) + 1) - √(n : ℝ))]
      linarith
  have h2 : ∀ j ∈ range N, (rate r e : ℝ≥0∞) * ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * ahead B M top (δ (0 + j) + 1) (0 + j + 1 : ℕ) h ≤ rate r e * a * ENNReal.ofReal (√(j + 1 : ℕ))⁻¹ := fun j hj => by
    simp only [zero_add]
    refine (mul_le_mul_right (hK j (mem_range.1 hj)) _).trans (le_of_eq ?_)
    have p : (0 : ℝ) < (j + 1 : ℕ) := by positivity
    have e : ((j + 1 : ℕ) : ℝ≥0∞)⁻¹ * ENNReal.ofReal √(j + 1 : ℕ) = ENNReal.ofReal (√(j + 1 : ℕ))⁻¹ := by
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_inv_of_pos p, ← ENNReal.ofReal_mul (by positivity)]
      congr 1
      have := Real.mul_self_sqrt p.le
      have p' := Real.sqrt_pos.2 p
      field_simp; rw [sq, this]
    rw [← e]; ring
  refine (from_here hY ht hW hδ hl N 0 h).trans ((add_le_add (hK 0 hN) (sum_le_sum h2)).trans ?_)
  rw [← mul_sum, ← ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity]
  calc _ ≤ a * 1 + rate r e * a * ENNReal.ofReal (2 * √N) := by
        gcongr
        · simp
        · exact h1 N
    _ = _ := by rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]; ring

/-- **Where one ask leaves something unknown, whatever is asked, the bound for one ask says nothing**: it grows as the episodes do. So with finitely many ways, or where an episode can come to nothing by chance. -/
theorem leaves {h : H} {c X : ℝ≥0∞} (hX : X ≠ ⊤) (hc : ∀ u, c ≤ next B M (cert B M top) h u) : X * c ≤ ahead B M top 1 X h :=
  le_iInf fun u => (mul_le_mul_right (hc u) X).trans ((next_mul B M hX h u).ge.trans le_add_self)

/-! ### There is such an agent -/

lemma ahead_meas (ht : Measurable top) [Countable U] {X : ℝ≥0∞} (hX : Measurable (ahead B M top 0 X)) (d) : Measurable (ahead B M top d X) := by
  induction d with
  | zero => exact hX
  | succ d ih => exact Measurable.iInf fun u => (lacks_meas ht u).add (next_meas B M ih u)

lemma cert_meas_of (ht : Measurable top) [Countable U] : Measurable (cert B M top) := Measurable.iInf fun u => lacks_meas ht u

/-- With finitely many ways there is one, of any depth, that finds the least. -/
theorem there_is [Finite U] [Nonempty U] (ht : Measurable top) (δ : ℕ → ℕ) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Lives B M top δ 0 act := by
  classical
  obtain ⟨a, sa⟩ := exists_surjective_nat U
  have mW : ∀ d (X : ℕ), Measurable (ahead B M top d X) := fun d X => ahead_meas ht ((cert_meas_of ht).const_mul _) d
  have ml : ∀ m u, Measurable fun h => line B M top (δ m) (m + 1 : ℕ) h u := fun m u => (lacks_meas ht u).add (next_meas B M (mW _ _) u)
  have ex : ∀ m h, ∃ i, line B M top (δ m) (m + 1 : ℕ) h (a i) ≤ ahead B M top (δ m + 1) (m + 1 : ℕ) h := fun m h => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => line B M top (δ m) (m + 1 : ℕ) h u)
    obtain ⟨i, rfl⟩ := sa u
    exact ⟨i, hu.le⟩
  refine ⟨fun m h => a (Nat.find (ex m h)), fun m => measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (ml m _) (mW _ _)), fun m h => ?_⟩
  simpa using Nat.find_spec (ex m h)

/-- **Any body with finitely many ways**, whatever its corners and its chances: one agent, for all beliefs, all lengths and all others at once. -/
theorem finitely_many [Finite U] [Nonempty U] (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (ht : Measurable top) :
    ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal (2 * (1 + 3 * (1 + Real.log N))) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  obtain ⟨act, ha, hl⟩ := there_is (B := B) (M := M) ht fun m => m
  refine ⟨act, ha, fun N hN σ' hσ' h => ?_⟩
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  refine (near_any hY ht (fun d X => ahead_meas ht ((cert_meas_of ht).const_mul _) d) ha hl hN hσ' h).trans (le_of_eq ?_)
  congr 1
  have : ((rate 1 0 : ℝ≥0) : ℝ≥0∞) = ENNReal.ofReal 3 := by
    rw [rate]; norm_num
  rw [this, ENNReal.ofReal_mul (p := 2) (by norm_num), ENNReal.ofReal_add (p := 1) (q := 3 * (1 + Real.log N)) (by norm_num) (by positivity), ENNReal.ofReal_mul (p := 3) (by norm_num)]
  simp

/-! ### The same line in what is paid -/

/-- What a way loses is what isn't known, and what it gives away by the mean. -/
theorem lacks_is (hY : 0 < Y) (hup : ∀ v u, B.pay v u ≤ top v) (hat : ∀ m, ∃ u, B.pay m u = top m) (ht : Measurable top) (h u) :
    lacks B M top h u = cert B M top h + ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) u) := by
  have two : ∀ u u', B.pay (M.mean h) u ≤ B.pay (M.mean h) u' → lacks B M top h u = lacks B M top h u' + ENNReal.ofReal (B.pay (M.mean h) u' - B.pay (M.mean h) u) := fun u u' huu => by
    set x := B.keys u' - B.keys u with hx
    set c := B.fare u' - B.fare u with hc
    have el : ∀ w, B.pay w u' - B.pay w u = x ⬝ᵥ w - c := fun w => by simp only [Body.pay, hx, hc, sub_dotProduct]; ring
    have mq : ∀ b : ℝ, Measurable fun w : k → ℝ => ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) := fun b => (((meas_dot measurable_const measurable_id).sub_const b).pow_const 2).ennreal_ofReal.const_mul _
    have sq : ∀ u b, ∫⁻ w, M.bel h w * (ENNReal.ofReal (top w - B.pay w u) + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2)) = lacks B M top h u + ENNReal.ofReal (1 / 4 * ((x ⬝ᵥ M.mean h - b) ^ 2 + x ⬝ᵥ M.C h *ᵥ x)) := fun u b => by
      simp only [mul_add (M.bel h _), mul_left_comm _ (ENNReal.ofReal (1 / 4))]
      rw [lintegral_add_left (f := fun w => M.bel h w * ENNReal.ofReal (top w - B.pay w u)) ((M.bel_meas h).mul (loss_meas ht u)), lintegral_const_mul (f := fun w => M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2)) _ ((M.bel_meas h).mul (((meas_dot measurable_const measurable_id).sub_const b).pow_const 2).ennreal_ofReal), M.square hY, ← ENNReal.ofReal_mul (by norm_num)]
      rfl
    have h1 : lacks B M top h u + ENNReal.ofReal (1 / 4 * ((x ⬝ᵥ M.mean h - (c + 1)) ^ 2 + x ⬝ᵥ M.C h *ᵥ x)) = lacks B M top h u' + ENNReal.ofReal (1 / 4 * ((x ⬝ᵥ M.mean h - (c - 1)) ^ 2 + x ⬝ᵥ M.C h *ᵥ x)) := by
      rw [← sq, ← sq]
      refine lintegral_congr fun w => congrArg _ ?_
      have a1 := hup w u; have a2 := hup w u'; have a3 := el w
      rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by linarith) (by positivity), ← ENNReal.ofReal_add (by linarith) (by positivity)]
      congr 1; nlinarith
    have q0 := form_nonneg (M.pos h) x
    have e2 : ENNReal.ofReal (1 / 4 * ((x ⬝ᵥ M.mean h - (c - 1)) ^ 2 + x ⬝ᵥ M.C h *ᵥ x)) = ENNReal.ofReal (B.pay (M.mean h) u' - B.pay (M.mean h) u) + ENNReal.ofReal (1 / 4 * ((x ⬝ᵥ M.mean h - (c + 1)) ^ 2 + x ⬝ᵥ M.C h *ᵥ x)) := by
      rw [← ENNReal.ofReal_add (sub_nonneg.2 huu) (by positivity), el]; congr 1; ring
    rw [e2, ← add_assoc] at h1
    exact (ENNReal.add_left_inj ENNReal.ofReal_ne_top).1 h1
  obtain ⟨b, hb⟩ := hat (M.mean h)
  have e : cert B M top h = lacks B M top h b := le_antisymm (iInf_le _ _) (le_iInf fun u => by rw [two u b (hb ▸ hup _ _)]; exact le_self_add)
  rw [e, ← hb]; exact two u b (hb ▸ hup _ _)

/-- **What isn't known after a way, and the best pay by the next mean**, add up to one number for all ways: so the least of the one is the most of the other. `u₀` is any way to count from. -/
theorem cert_or_top (hY : 0 < Y) (hup : ∀ v u, B.pay v u ≤ top v) (hat : ∀ m, ∃ u, B.pay m u = top m) (ht : Measurable top) (hc : Measurable (cert B M top)) (h u u₀) :
    next B M (cert B M top) h u + next B M (fun h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) u₀)) h u = lacks B M top h u₀ := by
  rw [← next_add B M hc, ← lacks_next hY ht h u₀ u]
  exact congrArg (fun f => next B M f h u) (funext fun h => (lacks_is hY hup hat ht h u₀).symm)
end Close

section Dare
variable {H : Type*} [MeasurableSpace H] {Y : ℝ}

/-- To stay, which pays nothing and tells nothing, or to go, which pays the hidden number and tells it through a noise of size `Y`. -/
def dare : Body Unit Bool Unit 1 where
  p _ _ := 1
  key _ u _ _ := if u then 1 else 0
  fare _ := 0
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := measurable_of_countable _
  mfare := measurable_const

/-- The best pay: what going pays, if it is more than nothing. -/
def better (v : Unit → ℝ) : ℝ := max 0 (v ())

lemma better_meas : Measurable better := measurable_const.max (measurable_pi_apply _)

lemma dare_pay (v : Unit → ℝ) (u) : dare.pay v u = if u then v () else 0 := by
  cases u <;> simp [Body.pay, Body.keys, dare, dotProduct]

lemma dare_up (v : Unit → ℝ) (u) : dare.pay v u ≤ better v := by
  rw [dare_pay, better]; split_ifs
  exacts [le_max_right _ _, le_max_left _ _]

lemma dare_best (m : Unit → ℝ) : ∃ u, dare.pay m u = better m := by
  rcases le_total (m ()) 0 with h | h
  · exact ⟨false, by simp [dare_pay, better, h]⟩
  · exact ⟨true, by simp [dare_pay, better, h]⟩

variable (M : Mind Unit H Y)

lemma next_goes {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ} (B : Body k U O L) (M : Mind k H Y) {f g : H → ℝ≥0∞} {h : H} {u : U}
    (hf : ∀ o h', Goes B M u o L h h' → f h' ≤ g h') : next B M f h u ≤ next B M g h u :=
  sum_le_sum fun o _ => mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' g => hf o h' g) _) _

/-- To stay leaves the record as good as it was. -/
lemma stay (h : H) (y : ℝ) : Same M h (M.nx h (dare.key 0 false ()) y) := by
  have e : dare.key 0 false () = 0 := by funext _; simp [dare]
  rw [e]
  refine ⟨?_, ?_⟩
  · rw [M.C_nx, Belief.stepP, Belief.kda, Belief.gain]; simp
  · rw [M.mean_nx, Belief.gain]; simp

lemma next_stay (hY : 0 < Y) {f : H → ℝ≥0∞} {h : H} {c : ℝ≥0∞} (hf : ∀ h', Same M h h' → f h' = c) : next dare M f h false = c := by
  have g : ∀ o h', Goes dare M false o 1 h h' → Same M h h' := by
    rintro ⟨⟩ h' ⟨y, rfl⟩; exact stay M h y
  exact le_antisymm ((next_goes dare M fun o h' k => (hf h' (g o h' k)).le).trans (next_const dare M hY c h _).le) ((next_const dare M hY c h _).ge.trans (next_goes dare M fun o h' k => (hf h' (g o h' k)).ge))

/-- The record it starts from: width 1, and going seems to lose 1. -/
def Shy (h : H) : Prop := M.C h = 1 ∧ M.mean h = fun _ => -1

/-- What isn't known there. -/
noncomputable def least : ℝ≥0∞ := ∫⁻ w : Unit → ℝ, ENNReal.ofReal (Belief.normalVec 1 (fun _ => -1) w) * ENNReal.ofReal (better w)

variable {M}

lemma shy_lacks {h : H} (s : Shy M h) : lacks dare M better h false = least := by
  simp only [lacks, Mind.bel, s.1, s.2, dare_pay, least]; simp

lemma shy_cert (hY : 0 < Y) {h : H} (s : Shy M h) : cert dare M better h = least := by
  have := lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h false
  rw [shy_lacks s, s.2] at this
  simpa [better, dare_pay] using this.symm

lemma shy_go (hY : 0 < Y) {h : H} (s : Shy M h) : lacks dare M better h true = least + 1 := by
  rw [lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h true, shy_cert hY s, s.2]
  simp [better, dare_pay]

/-- By a normal of width `√C` about it the mean's own way loses no more than `s`, if `C ≤ s²`. -/
lemma near_mean (hY : 0 < Y) (h : H) {s : ℝ} (hs : 0 < s) (hC : M.C h () () ≤ s ^ 2) : lacks dare M better h (decide (0 < M.mean h ())) ≤ ENNReal.ofReal s := by
  have h1 := M.squares hY h (ι := Unit) (f := fun w => better w - dare.pay w (decide (0 < M.mean h ()))) 0 (fun _ _ => 1) (a := s / 2) (r := 1 / (2 * s)) (by positivity) (by positivity) (fun w => sub_nonneg.2 (dare_up w _)) fun w => by
    have e : (∑ l : Unit, ((fun _ _ => 1 : Unit → Unit → ℝ) l ⬝ᵥ (w - M.mean h)) ^ 2) = (w () - M.mean h ()) ^ 2 := by simp [dotProduct]
    rw [e, zero_dotProduct, add_zero]
    set x := w () - M.mean h () with hx
    have h2 : |x| ≤ s / 2 + 1 / (2 * s) * x ^ 2 := by
      have : s / 2 + 1 / (2 * s) * x ^ 2 - |x| = (s - |x|) ^ 2 / (2 * s) := by rw [← sq_abs x]; field_simp; ring
      have : 0 ≤ (s - |x|) ^ 2 / (2 * s) := by positivity
      linarith
    refine le_trans ?_ h2
    rw [dare_pay, better]
    have a1 := le_abs_self x; have a2 := neg_abs_le x; have a3 := abs_nonneg x
    by_cases hm : 0 < M.mean h ()
    · simp only [hm, decide_true, ite_true]
      rcases le_total 0 (w ()) with k | k
      · rw [max_eq_right k]; linarith
      · rw [max_eq_left k]; linarith
    · simp only [hm, decide_false, Bool.false_eq_true, ite_false]
      rcases le_total 0 (w ()) with k | k
      · rw [max_eq_right k]; linarith
      · rw [max_eq_left k]; linarith
  refine h1.trans (ENNReal.ofReal_le_ofReal ?_)
  have e : (∑ l : Unit, (fun _ _ => 1 : Unit → Unit → ℝ) l ⬝ᵥ M.C h *ᵥ (fun _ _ => 1 : Unit → Unit → ℝ) l) = M.C h () () := by simp [dotProduct, mulVec]
  rw [e]
  have : 1 / (2 * s) * M.C h () () ≤ 1 / (2 * s) * s ^ 2 := by gcongr
  have : 1 / (2 * s) * s ^ 2 = s / 2 := by field_simp
  linarith

lemma known_one (h : H) : 0 < (M.C h)⁻¹ () () ∧ M.C h () () = 1 / (M.C h)⁻¹ () () := by
  have e : M.C h () () * (M.C h)⁻¹ () () = 1 := by
    have := congrFun (congrFun (mul_nonsing_inv (M.C h) ((isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)) ()) ()
    simpa [Matrix.mul_apply] using this
  have p := (M.pos h).diag_pos (i := ())
  have q := (M.pos h).inv.diag_pos (i := ())
  exact ⟨q, by rw [eq_div_iff q.ne']; exact e⟩

/-- **One ask hardly ever turns it**: the best pay by the next mean, where going seems to lose 1. -/
lemma hardly (hY : 0 < Y) {h : H} (s : Shy M h) : next dare M (fun h => ENNReal.ofReal (better (M.mean h))) h true ≤ ENNReal.ofReal (1 / (Y ^ 2 + 1) * Real.exp (-(Y ^ 2 + 1) / 2)) := by
  set v := Y ^ 2 + 1 with hv
  have v0 : 0 < v := by positivity
  have ez : dare.key 0 true () = fun _ => 1 := by funext _; simp [dare]
  have m1 : Measurable fun p : (Unit → ℝ) × H => ENNReal.ofReal (better (M.mean p.2)) := (better_meas.comp (M.mmean.comp measurable_snd)).ennreal_ofReal
  have sp : Belief.spread (Y ^ 2) (M.C h) (fun _ => 1) = v := by rw [s.1, Belief.spread]; simp [dotProduct, hv]
  have h1 : next dare M (fun h => ENNReal.ofReal (better (M.mean h))) h true = ∫⁻ y, ENNReal.ofReal (Belief.normal (-1) v y) * ENNReal.ofReal (better (M.mean (M.nx h (fun _ => 1) y))) := by
    have := M.bayes hY (f := fun _ h => ENNReal.ofReal (better (M.mean h))) m1 h (fun _ => 1)
    simp only [bel_const, sp] at this
    have e2 : (fun _ => 1 : Unit → ℝ) ⬝ᵥ M.mean h = -1 := by rw [s.2]; simp [dotProduct]
    rw [e2] at this
    rw [← this, next, after]
    simp only [Body.tell, ez]
    simp [dare]
  have e3 : ∀ y, M.mean (M.nx h (fun _ => 1) y) () = -1 + (y + 1) / v := fun y => by
    rw [M.mean_nx, Belief.gain, sp, s.1, s.2]; simp [dotProduct]; ring
  have h2 : ∀ y, ENNReal.ofReal (Belief.normal (-1) v y) * ENNReal.ofReal (better (M.mean (M.nx h (fun _ => 1) y))) ≤ ENNReal.ofReal (Belief.normal (v - 1) v y) * ENNReal.ofReal (1 / v * Real.exp (-v / 2)) := fun y => by
    rw [← ENNReal.ofReal_mul (normal_nonneg _ _ _), ← ENNReal.ofReal_mul (normal_nonneg _ _ _)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [better, e3]
    have a1 : max 0 (-1 + (y + 1) / v) ≤ 1 / v * Real.exp (y + 1 - v) := by
      refine max_le (by positivity) ?_
      have := Real.add_one_le_exp (y + 1 - v)
      have e : -1 + (y + 1) / v = 1 / v * (y + 1 - v) := by field_simp; ring
      rw [e]; gcongr; linarith
    refine (mul_le_mul_of_nonneg_left a1 (normal_nonneg _ _ _)).trans (le_of_eq ?_)
    unfold Belief.normal
    have e : Real.exp (-(v⁻¹ * (y - -1) ^ 2) / 2) * Real.exp (y + 1 - v) = Real.exp (-(v⁻¹ * (y - (v - 1)) ^ 2) / 2) * Real.exp (-v / 2) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; field_simp; ring
    linear_combination (√(2 * Real.pi * v))⁻¹ * (1 / v) * e
  rw [h1]
  exact (lintegral_mono h2).trans (nrm_times v0 _ _).le

lemma least_le (hY : 0 < Y) {h : H} (s : Shy M h) : least ≤ 1 := by
  have := near_mean hY h (s := 1) one_pos (by rw [s.1]; simp)
  rw [← shy_cert hY s]
  exact (iInf_le _ _).trans (this.trans (by simp))

/-- **So the agent of one ask stays**, for `Y ^ 4` episodes. -/
lemma stays (hY : 0 < Y) {act : ℕ → H → Bool} (hl : Lives dare M better (fun _ => 0) 0 act) {m : ℕ} (hm : (m + 1 : ℕ) ≤ Y ^ 4) {h : H} (s : Shy M h) : act m h = false := by
  by_contra ha
  have ha : act m h = true := by simpa using ha
  have h1 := hl m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul, ha] at h1
  have h2 : line dare M better 0 (m + 1 : ℕ) h true ≤ line dare M better 0 (m + 1 : ℕ) h false := h1.trans (iInf_le _ false)
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have Xt : X ≠ ⊤ := ENNReal.natCast_ne_top _
  have hc := cert_meas_of (B := dare) (M := M) better_meas
  have e1 : ∀ u, next dare M (ahead dare M better 0 X) h u = X * next dare M (cert dare M better) h u := fun u => next_mul dare M Xt h u
  have e2 : next dare M (cert dare M better) h false = least := next_stay M hY fun h' k => by rw [← cert_flat _ _ k, shy_cert hY s]
  have e3 := cert_or_top (B := dare) (M := M) hY dare_up dare_best better_meas hc h true false
  have e4 : ∀ h : H, better (M.mean h) - dare.pay (M.mean h) false = better (M.mean h) := fun h => by simp [dare_pay]
  simp only [e4] at e3
  rw [shy_lacks s] at e3
  rw [line, line, e1, e1, e2, shy_go hY s, shy_lacks s, add_assoc] at h2
  have lt : least ≠ ⊤ := ((least_le hY s).trans_lt ENNReal.one_lt_top).ne
  have ct : next dare M (cert dare M better) h true ≠ ⊤ := ne_top_of_le_ne_top lt ((cert_next hY better_meas h true).trans (shy_cert hY s).le)
  have h3 := (ENNReal.add_le_add_iff_left lt).1 h2
  rw [← e3, mul_add, add_comm 1, ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top Xt ct)] at h3
  have h4 := h3.trans (mul_le_mul_right (hardly hY s) X)
  rw [hX, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_one, ENNReal.ofReal_le_ofReal_iff (by positivity)] at h4
  set v := Y ^ 2 + 1 with hv
  have v0 : 0 < v := by positivity
  have v1 : Y ^ 4 ≤ v ^ 2 := by rw [hv]; nlinarith [sq_nonneg Y]
  have h5 : (1 : ℝ) ≤ v * Real.exp (-v / 2) := h4.trans (by
    calc _ ≤ v ^ 2 * (1 / v * Real.exp (-v / 2)) := by gcongr; exact hm.trans v1
      _ = _ := by field_simp)
  have h6 := Real.quadratic_le_exp_of_nonneg (x := v / 2) (by positivity)
  have h7 : Real.exp (-v / 2) * Real.exp (v / 2) = 1 := by rw [← Real.exp_add]; simp [neg_div]
  have h8 : Real.exp (v / 2) ≤ v := by
    have := mul_le_mul_of_nonneg_right h5 (Real.exp_pos (v / 2)).le
    rw [mul_assoc, h7] at this; linarith
  nlinarith [sq_nonneg (v / 2 - 1)]

lemma stays_on (hY : 0 < Y) {act : ℕ → H → Bool} (hl : Lives dare M better (fun _ => 0) 0 act) (n) : ∀ m : ℕ, ((m + n : ℕ) : ℝ) ≤ Y ^ 4 → ∀ h, Shy M h → lost dare M better act n m h = n * least := by
  induction n with
  | zero => intro m _ h _; simp [lost]
  | succ n ih =>
    intro m hm h s
    have hm1 : ((m + 1 : ℕ) : ℝ) ≤ Y ^ 4 := le_trans (by exact_mod_cast (by omega : m + 1 ≤ m + (n + 1))) hm
    rw [lost, stays hY hl hm1 s, shy_lacks s, next_stay M hY fun h' k => ih (m + 1) (by rw [show m + 1 + n = m + (n + 1) by ring]; exact hm) h' ⟨k.1 ▸ s.1, k.2 ▸ s.2⟩]
    push_cast; ring

/-- The other: it goes `n` times, whatever it is told, and then lives by the mean. -/
noncomputable def bold (M : Mind Unit H Y) (n m : ℕ) (h : H) : Bool := if m < n then true else decide (0 < M.mean h ())

lemma bold_meas (n m) : Measurable (bold M n m) := by
  unfold bold; split_ifs
  · exact measurable_const
  · have e : (fun h => decide (0 < M.mean h ())) = fun h => if 0 < M.mean h () then true else false := by funext h; split_ifs with k <;> simp [k]
    rw [e]; exact Measurable.ite (measurableSet_lt measurable_const ((measurable_pi_apply ()).comp M.mmean)) measurable_const measurable_const

lemma told_go (hY : 0 < Y) {h h' : H} {u : Bool} (g : Goes dare M u () 1 h h') : (M.C h')⁻¹ () () = (M.C h)⁻¹ () () + if u then (Y ^ 2)⁻¹ else 0 := by
  rw [goes_told dare M hY _ _ _ _ _ g]
  cases u <;> simp [Body.told, dare, vecMulVec_apply]

lemma bold_after (hY : 0 < Y) {n : ℕ} {s : ℝ} (hs : 0 < s) (j) : ∀ m, n ≤ m → ∀ h, 1 / s ^ 2 ≤ (M.C h)⁻¹ () () → lost dare M better (bold M n) j m h ≤ j * ENNReal.ofReal s := by
  induction j with
  | zero => exact fun _ _ _ _ => zero_le
  | succ j ih =>
    intro m hm h hh
    obtain ⟨k0, k1⟩ := known_one (M := M) h
    have e : bold M n m h = decide (0 < M.mean h ()) := by rw [bold, ite_eq_right (by omega)]
    have h1 : lacks dare M better h (bold M n m h) ≤ ENNReal.ofReal s := by
      rw [e]; refine near_mean hY h hs ?_
      rw [k1, div_le_iff₀ k0]
      calc (1 : ℝ) = s ^ 2 * (1 / s ^ 2) := by field_simp
        _ ≤ _ := by gcongr
    have h2 : next dare M (lost dare M better (bold M n) j (m + 1)) h (bold M n m h) ≤ j * ENNReal.ofReal s :=
      (next_goes dare M (g := fun _ => j * ENNReal.ofReal s) fun o h' g => ih (m + 1) (by omega) h' (by
        rw [told_go hY g]; refine hh.trans (le_add_of_nonneg_right ?_); split_ifs <;> positivity)).trans (next_const dare M hY _ h _).le
    rw [lost]
    refine (add_le_add h1 h2).trans (le_of_eq ?_)
    push_cast; ring

lemma bold_before (hY : 0 < Y) {n : ℕ} {s : ℝ} (hs : 0 < s) (j i) : ∀ m, m + i = n → ∀ h, 1 / s ^ 2 ≤ (M.C h)⁻¹ () () + i * (Y ^ 2)⁻¹ → lost dare M better (bold M n) (i + j) m h ≤ i * lacks dare M better h true + j * ENNReal.ofReal s := by
  induction i with
  | zero =>
    intro m hm h hh
    rw [Nat.zero_add]
    exact (bold_after hY hs j m (by omega) h (by simpa using hh)).trans (by simp)
  | succ i ih =>
    intro m hm h hh
    have e : bold M n m h = true := by rw [bold, ite_eq_left (by omega)]
    have ml := lacks_meas (B := dare) (M := M) better_meas true
    rw [show i + 1 + j = (i + j) + 1 by ring, lost, e]
    have h2 : next dare M (lost dare M better (bold M n) (i + j) (m + 1)) h true ≤ i * lacks dare M better h true + j * ENNReal.ofReal s := by
      refine (next_goes dare M (g := fun h => i * lacks dare M better h true + j * ENNReal.ofReal s) fun o h' g => ih (m + 1) (by omega) h' (by
        rw [told_go hY g, ite_eq_left rfl]; push_cast at hh; linarith)).trans ?_
      rw [next_add dare M (ml.const_mul _), next_mul dare M (ENNReal.natCast_ne_top _), lacks_next hY better_meas, next_const dare M hY]
    refine (add_le_add le_rfl h2).trans (le_of_eq ?_)
    push_cast; ring

lemma least_pos : 0 < least := by
  rw [pos_iff_ne_zero]
  intro h0
  have c1 : Continuous fun w : Unit → ℝ => Belief.normalVec (1 : Matrix Unit Unit ℝ) (fun _ => -1) w * better w := (normalVec_cont _ _).mul (continuous_const.max (continuous_apply _))
  have e : least = ∫⁻ w : Unit → ℝ, ENNReal.ofReal (Belief.normalVec 1 (fun _ => -1) w * better w) := lintegral_congr fun w => (ENNReal.ofReal_mul (normalVec_nonneg _ _ _)).symm
  rw [e, lintegral_eq_zero_iff c1.measurable.ennreal_ofReal] at h0
  have h1 := (ENNReal.continuous_ofReal.comp c1).ae_eq_iff_eq volume (g := fun _ => 0) continuous_const |>.1 h0
  have h2 := congrFun h1 fun _ => 1
  simp only [Function.comp, ENNReal.ofReal_eq_zero] at h2
  have : 0 < Belief.normalVec (1 : Matrix Unit Unit ℝ) (fun _ => -1) (fun _ => 1) := by unfold Belief.normalVec; simp; positivity
  simp [better] at h2; linarith

/-- **One ask isn't enough.** Two ways and one number. The agent of one ask never goes in `t ^ 12` episodes, and loses `least` in each. The other goes `t ^ 10` times and then lives by the mean, and loses `3 t ^ 10` at most. -/
theorem one_ask_stays {t : ℕ} (ht : 0 < t) (M : Mind Unit H ((t : ℝ) ^ 3)) {h : H} (s : Shy M h) {act : ℕ → H → Bool} (ha : ∀ m, Measurable (act m)) (hl : Lives dare M better (fun _ => 0) 0 act) :
    ∫⁻ w, M.bel h w * dare.lose M better (run act (t ^ 12)) (t ^ 12) w h = (t ^ 12 : ℕ) * least ∧
      ∫⁻ w, M.bel h w * dare.lose M better (run (bold M (t ^ 10)) (t ^ 12)) (t ^ 12) w h ≤ 3 * (t ^ 10 : ℕ) := by
  have t0 : (0 : ℝ) < t := by exact_mod_cast ht
  have hY : (0 : ℝ) < (t : ℝ) ^ 3 := by positivity
  rw [lost_is hY better_meas ha _ _ le_rfl, lost_is hY better_meas (bold_meas _) _ _ le_rfl, Nat.sub_self]
  refine ⟨stays_on hY hl _ 0 (by push_cast; rw [zero_add, ← pow_mul]) h s, ?_⟩
  have e : t ^ 12 = t ^ 10 + (t ^ 12 - t ^ 10) := (Nat.add_sub_cancel' (Nat.pow_le_pow_right ht (by norm_num))).symm
  rw [e]
  refine (bold_before hY (s := 1 / (t : ℝ) ^ 2) (by positivity) _ _ 0 (zero_add _) h ?_).trans ?_
  · rw [s.1]; push_cast
    have : 1 / (1 / (t : ℝ) ^ 2) ^ 2 = (t : ℝ) ^ 10 * (((t : ℝ) ^ 3) ^ 2)⁻¹ := by field_simp
    rw [this]; simp
  · rw [shy_go hY s]
    have h1 : ((t ^ 12 - t ^ 10 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (1 / (t : ℝ) ^ 2) ≤ (t ^ 10 : ℕ) := by
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
      refine ENNReal.ofReal_le_ofReal ?_
      calc _ ≤ ((t ^ 12 : ℕ) : ℝ) * (1 / (t : ℝ) ^ 2) := by gcongr; exact Nat.sub_le _ _
        _ = _ := by push_cast; field_simp
    calc _ ≤ ((t ^ 10 : ℕ) : ℝ≥0∞) * (1 + 1) + (t ^ 10 : ℕ) := by gcongr; exact least_le hY s
      _ = _ := by ring

/-- **So no constant does for one ask, nor one with a log**: whatever `K`, there is such a body and a length where the agent of one ask loses more than `K (1 + log N)` times what another does. -/
theorem no_constant (K : ℝ≥0) : ∃ t : ℕ, 0 < t ∧ ∀ (M : Mind Unit H ((t : ℝ) ^ 3)) (h : H), Shy M h → ∀ act : ℕ → H → Bool, (∀ m, Measurable (act m)) → Lives dare M better (fun _ => 0) 0 act →
    ∃ σ' : ℕ → H → Bool, (∀ n, Measurable (σ' n)) ∧ ENNReal.ofReal (K * (1 + Real.log (t ^ 12 : ℕ))) * ∫⁻ w, M.bel h w * dare.lose M better σ' (t ^ 12) w h < ∫⁻ w, M.bel h w * dare.lose M better (run act (t ^ 12)) (t ^ 12) w h := by
  obtain ⟨a, _, a1, al⟩ := ENNReal.lt_iff_exists_real_btwn.1 least_pos
  have a0 := ENNReal.ofReal_pos.1 a1
  obtain ⟨t, ht⟩ := exists_nat_gt (max 1 (39 * K / a))
  have t1 : (1 : ℝ) < t := (le_max_left _ _).trans_lt ht
  have t2 : 39 * K / a < t := (le_max_right _ _).trans_lt ht
  have t0 : 0 < t := by exact_mod_cast (zero_lt_one.trans t1)
  refine ⟨t, t0, fun M h s act ha hl => ⟨run (bold M (t ^ 10)) (t ^ 12), fun n => bold_meas (M := M) (t ^ 10) (t ^ 12 - 1 - n), ?_⟩⟩
  obtain ⟨h1, h2⟩ := one_ask_stays t0 M s ha hl
  rw [h1]
  have K0 : (0 : ℝ) ≤ K := K.2
  have l0 := Real.log_nonneg t1.le
  have l1 : Real.log t ≤ t := (Real.log_le_sub_one_of_pos (by linarith)).trans (by linarith)
  have e : Real.log (t ^ 12 : ℕ) = 12 * Real.log t := by push_cast; rw [Real.log_pow]; norm_num
  refine (mul_le_mul_right h2 _).trans_lt ?_
  calc _ = ENNReal.ofReal (K * (1 + 12 * Real.log t) * (3 * (t : ℝ) ^ 10)) := by
        rw [e, ENNReal.ofReal_mul (p := K * (1 + 12 * Real.log t)) (by positivity), ENNReal.ofReal_mul (p := 3) (by norm_num), ← ENNReal.ofReal_natCast (t ^ 10)]; push_cast; simp
    _ ≤ ENNReal.ofReal ((t : ℝ) ^ 12 * a) := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [div_lt_iff₀ a0] at t2
        have : K * (1 + 12 * Real.log t) ≤ K * (13 * t) := by gcongr; linarith
        calc _ ≤ K * (13 * t) * (3 * (t : ℝ) ^ 10) := by gcongr
          _ = (39 * K) * (t * (t : ℝ) ^ 10) := by ring
          _ ≤ (t * a) * (t * (t : ℝ) ^ 10) := by gcongr
          _ = _ := by ring
    _ = (t ^ 12 : ℕ) * ENNReal.ofReal a := by rw [ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_natCast]; push_cast; rfl
    _ < _ := ENNReal.mul_lt_mul_right (by exact_mod_cast (pow_pos t0 12).ne') (ENNReal.natCast_ne_top _) al

/-! ### There is such a record -/

open Classical in
/-- The filter itself as the record. -/
noncomputable def plain (hY : 0 < Y) : Mind Unit ({P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)) Y where
  C h := h.1
  mean h := h.2
  nx h z y := (⟨Belief.stepP (Y ^ 2) z h.1, Belief.stepP_posDef (by positivity) h.1.2⟩, h.2 + (y - z ⬝ᵥ h.2) • Belief.gain (Y ^ 2) h.1 z)
  pos h := h.1.2
  mC := measurable_subtypeVal.comp measurable_fst
  mmean := measurable_snd
  mnx := by
    have mP : Measurable fun p : ({P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)) × (Unit → ℝ) × ℝ => (p.1.1 : Matrix Unit Unit ℝ) := measurable_subtypeVal.comp measurable_fst.fst
    have mz : Measurable fun p : ({P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)) × (Unit → ℝ) × ℝ => p.2.1 := measurable_snd.fst
    have mg := fun i => meas_gain (Y ^ 2) mP mz i
    refine Measurable.prodMk (Measurable.subtype_mk (meas_kda mg mz measurable_const mP)) (measurable_fst.snd.add ?_)
    exact Measurable.of_eval fun i => (measurable_snd.snd.sub (meas_dot mz measurable_fst.snd)).mul (mg i)
  C_nx _ _ _ := rfl
  mean_nx _ _ _ := rfl

/-- All in one, with nothing left open: such a body, record and agent there are. -/
theorem one_ask_fails (K : ℝ≥0) : ∃ (t : ℕ) (hY : (0 : ℝ) < (t : ℝ) ^ 3) (h : {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)) (act σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool), (∀ m, Measurable (act m)) ∧ (∀ n, Measurable (σ' n)) ∧
    Lives dare (plain hY) better (fun _ => 0) 0 act ∧
      ENNReal.ofReal (K * (1 + Real.log (t ^ 12 : ℕ))) * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' (t ^ 12) w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act (t ^ 12)) (t ^ 12) w h := by
  obtain ⟨t, t0, ht⟩ := no_constant (H := {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)) K
  have hY : (0 : ℝ) < (t : ℝ) ^ 3 := by positivity
  obtain ⟨act, ha, hl⟩ := there_is (B := dare) (M := plain hY) better_meas fun _ => 0
  obtain ⟨σ', hσ, h1⟩ := ht (plain hY) (⟨1, PosDef.one⟩, fun _ => -1) ⟨rfl, rfl⟩ act ha hl
  exact ⟨t, hY, _, act, σ', ha, hσ, hl, h1⟩
end Dare
end OneLine
end Bamdp

#print axioms Bamdp.OneLine.next_swap
#print axioms Bamdp.OneLine.ahead_next
#print axioms Bamdp.OneLine.twice
#print axioms Bamdp.OneLine.one_line
#print axioms Bamdp.OneLine.from_here
#print axioms Bamdp.OneLine.one_within
#print axioms Bamdp.OneLine.near_within
#print axioms Bamdp.OneLine.by_root
#print axioms Bamdp.OneLine.ahead_twice
#print axioms Bamdp.OneLine.near_any
#print axioms Bamdp.OneLine.there_is
#print axioms Bamdp.OneLine.finitely_many
#print axioms Bamdp.OneLine.lacks_is
#print axioms Bamdp.OneLine.cert_or_top
#print axioms Bamdp.OneLine.leaves
#print axioms Bamdp.OneLine.one_ask_stays
#print axioms Bamdp.OneLine.no_constant
#print axioms Bamdp.OneLine.one_ask_fails
