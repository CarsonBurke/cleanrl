import P1

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnUnbroken
open Gaussian PricedEpisodes OneLine

/-! ### The weights -/

/-- The weight of the act after `t` acts. -/
noncomputable def wgt (t : ℕ) : ℝ≥0∞ := (((t + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ 2

/-- **What a loss after the next act counts for beside one now**: `((t + 1) / (t + 2))²`, after `t` acts. -/
noncomputable def fade (t : ℕ) : ℝ≥0∞ := (((t + 1 : ℕ) : ℝ≥0∞) * ((t + 2 : ℕ) : ℝ≥0∞)⁻¹) ^ 2

lemma num0 (t : ℕ) : ((t + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero t
lemma wgt0 (t : ℕ) : wgt t ≠ 0 := pow_ne_zero _ (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
lemma wgtt (t : ℕ) : wgt t ≠ ⊤ := ENNReal.pow_ne_top (ENNReal.inv_ne_top.2 (num0 t))
lemma fadet (t : ℕ) : fade t ≠ ⊤ := ENNReal.pow_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (ENNReal.inv_ne_top.2 (num0 (t + 1))))

lemma wgt_fade (t : ℕ) : wgt t * fade t = wgt (t + 1) := by
  rw [wgt, fade, wgt, ← mul_pow, ← mul_assoc, ENNReal.inv_mul_cancel (num0 t) (ENNReal.natCast_ne_top _), one_mul]

lemma wgt_down {s t : ℕ} (h : s ≤ t) : wgt t ≤ wgt s := pow_le_pow_left₀ zero_le (ENNReal.inv_le_inv.2 (by exact_mod_cast Nat.succ_le_succ h)) 2

/-- To `t` acts more the weight falls to a quarter at most. -/
lemma wgt_far (t : ℕ) : wgt t ≤ 4 * wgt (t + t) := by
  have e : ((t + t + 1 : ℕ) : ℝ≥0∞) ≤ 2 * (t + 1 : ℕ) := by exact_mod_cast (by omega : t + t + 1 ≤ 2 * (t + 1))
  have h1 : ((t + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ 2 * ((t + t + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
    rw [← ENNReal.inv_le_inv] at e
    rw [ENNReal.mul_inv (by simp) (by simp)] at e
    calc ((t + 1 : ℕ) : ℝ≥0∞)⁻¹ = 2 * (2⁻¹ * ((t + 1 : ℕ) : ℝ≥0∞)⁻¹) := by rw [← mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]
      _ ≤ _ := mul_le_mul_right e _
  calc _ ≤ (2 * ((t + t + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ 2 := pow_le_pow_left₀ zero_le h1 2
    _ = _ := by rw [mul_pow, wgt]; norm_num

lemma wgt_mul (t i : ℕ) : wgt (t + i * (t + 1)) = wgt t * wgt i := by
  rw [wgt, wgt, wgt, ← mul_pow, ← ENNReal.mul_inv (Or.inl (num0 t)) (Or.inl (ENNReal.natCast_ne_top _))]
  congr 2; push_cast; ring

/-- `1 + 1/4 + 1/9 + …` is under `2`. -/
lemma wgt_sum (j : ℕ) : ∑ i ∈ range j, wgt i ≤ 2 := by
  have h : ∀ j : ℕ, ∑ i ∈ range (j + 1), (((i : ℝ) + 1)⁻¹) ^ 2 ≤ 2 - ((j : ℝ) + 1)⁻¹ := fun j => by
    induction j with
    | zero => norm_num
    | succ j ih =>
      rw [sum_range_succ]
      have h0 : (0 : ℝ) < (j : ℝ) + 1 := by positivity
      have : (((j + 1 : ℕ) : ℝ) + 1)⁻¹ ^ 2 + (((j + 1 : ℕ) : ℝ) + 1)⁻¹ ≤ ((j : ℝ) + 1)⁻¹ := by
        push_cast
        rw [← sub_nonneg]
        have : ((j : ℝ) + 1)⁻¹ - (((j : ℝ) + 1 + 1)⁻¹ ^ 2 + ((j : ℝ) + 1 + 1)⁻¹) = ((j : ℝ) + 1)⁻¹ * ((j : ℝ) + 1 + 1)⁻¹ ^ 2 := by field_simp; ring
        rw [this]; positivity
      linarith
  have e : ∀ i : ℕ, wgt i = ENNReal.ofReal ((((i : ℝ) + 1)⁻¹) ^ 2) := fun i => by
    rw [wgt, ENNReal.ofReal_pow (by positivity), ENNReal.ofReal_inv_of_pos (by positivity)]
    congr 3; rw [← Nat.cast_succ, ENNReal.ofReal_natCast]
  rcases j with _ | j
  · simp
  simp only [e]
  rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity]
  refine (ENNReal.ofReal_le_ofReal ((h j).trans (sub_le_self _ (by positivity)))).trans (by simp)

section Critic
variable {k H X U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [Fintype O] {Y : ℝ}
variable (B : Land k X U O) (M : Mind k H Y)

/-! ### The equation -/

/-- One act now, and then what the critic says, a little faded. -/
noncomputable def now (W : ℕ → X → H → ℝ≥0∞) (t : ℕ) (x : X) (h : H) (u : U) : ℝ≥0∞ := miss B M x h u + fade t * step B M (W (t + 1)) x h u

/-- **The equation**: `W t x h` is the least, over the acts, of what is lost now and what `W` says after it, the latter `((t + 1) / (t + 2))²` times. -/
def Own (W : ℕ → X → H → ℝ≥0∞) : Prop := ∀ t x h, W t x h = ⨅ u, now B M W t x h u

/-- Along the agent's own acts the critic `W` falls by a share `s` of what is lost, but for a shortfall `r t x h`. The shortfall may be the critic's, or the choice's. -/
def Goes (W : ℕ → X → H → ℝ≥0∞) (s : ℝ≥0∞) (r : ℕ → X → H → ℝ≥0∞) (act : ℕ → X → H → U) : Prop :=
  ∀ t x h, s * miss B M x h (act t x h) + fade t * step B M (W (t + 1)) x h (act t x h) ≤ W t x h + r t x h

/-- The equation used `d` times on a critic that says nought. -/
noncomputable def look : ℕ → ℕ → X → H → ℝ≥0∞
  | 0, _, _, _ => 0
  | d + 1, t, x, h => ⨅ u, miss B M x h u + fade t * step B M (look d (t + 1)) x h u

/-- The best plan by the weights: `n` acts, and `f` at its end. -/
noncomputable def plan (f : X → H → ℝ≥0∞) : ℕ → ℕ → X → H → ℝ≥0∞
  | 0, _, x, h => f x h
  | n + 1, t, x, h => ⨅ u, wgt t * miss B M x h u + step B M (plan f n (t + 1)) x h u

/-- **Where life began isn't much better a place than any other**: from any place `x` the best plan for any number of acts loses no more than from `x₀`, but for a price `P`. -/
def Back (x₀ : X) (P : H → ℝ≥0∞) : Prop := ∀ n x h, best B M n x h ≤ best B M n x₀ h + P h

variable {B M} {act : ℕ → X → H → U} {W r : ℕ → X → H → ℝ≥0∞} {x₀ : X} {P : H → ℝ≥0∞} {s : ℝ≥0∞}

lemma plan_mono {f g : X → H → ℝ≥0∞} (h : ∀ x h, f x h ≤ g x h) (n) : ∀ t x h, plan B M f n t x h ≤ plan B M g n t x h := by
  induction n with
  | zero => exact fun _ => h
  | succ n ih => exact fun t x h => iInf_mono fun u => add_le_add le_rfl (step_mono (ih _) x h u)

lemma plan_cut (f : X → H → ℝ≥0∞) (m n) : ∀ t, plan B M f (m + n) t = plan B M (plan B M f m (t + n)) n t := by
  induction n with
  | zero => exact fun t => rfl
  | succ n ih =>
    intro t; funext x h
    change plan B M f ((m + n) + 1) t x h = _
    rw [plan, plan, ih, show t + 1 + n = t + (n + 1) by omega]

lemma look_plan [Nonempty U] (d) : ∀ t x h, wgt t * look B M d t x h = plan B M (fun _ _ => 0) d t x h := by
  induction d with
  | zero => exact fun _ _ _ => mul_zero _
  | succ d ih =>
    intro t x h
    rw [look, plan, ENNReal.mul_iInf_of_ne (wgt0 t) (wgtt t)]
    refine iInf_congr fun u => ?_
    rw [mul_add, ← mul_assoc, wgt_fade, ← step_mul (wgtt _)]
    rw [show (fun x h => wgt (t + 1) * look B M d (t + 1) x h) = plan B M (fun _ _ => 0) d (t + 1) from funext fun x => funext (ih _ x)]

/-- A plan with an end that hangs on the record alone. The step where learning helps, and never harms. -/
lemma plan_le {f : H → ℝ≥0∞} (hf : Fair M f) (n) : ∀ t x h, plan B M (fun _ => f) n t x h ≤ wgt t * best B M n x h + f h := by
  induction n with
  | zero => exact fun t x h => by rw [plan]; exact le_add_self
  | succ n ih =>
    intro t x h
    rw [plan, best, ENNReal.mul_iInf_of_ne (wgt0 t) (wgtt t), ENNReal.iInf_add]
    refine iInf_mono fun u => ?_
    calc _ ≤ wgt t * miss B M x h u + step B M (fun x h => f h + wgt t * best B M n x h) x h u := add_le_add le_rfl (step_mono (fun x h => ((ih _ x h).trans (add_comm _ _).le).trans (add_le_add le_rfl (mul_le_mul_left (wgt_down t.le_succ) _))) x h u)
      _ ≤ wgt t * miss B M x h u + (f h + wgt t * step B M (best B M n) x h u) := by
        rw [step_add (f := fun _ => f) fun _ => hf.meas, step_mul (wgtt t)]
        exact add_le_add le_rfl (add_le_add (step_fair hf x h u) le_rfl)
      _ = _ := by ring

/-- **The plan begun again and again**, every `n` acts, from wherever it has come to. -/
lemma plan_again (hY : 0 < Y) (hV : ∀ n x, Measurable (best B M n x)) (hP : Fair M P) (hB : Back B M x₀ P) (n j) : ∀ t x h,
    plan B M (fun _ _ => 0) (j * n) t x h ≤ (∑ i ∈ range j, wgt (t + i * n)) * (best B M n x₀ h + P h) := by
  induction j with
  | zero => intro t x h; simp [plan]
  | succ j ih =>
    intro t x h
    have ct : ∑ i ∈ range j, wgt (t + n + i * n) ≠ ⊤ := ENNReal.sum_ne_top.2 fun _ _ => wgtt _
    rw [Nat.succ_mul, plan_cut]
    refine (plan_mono (ih (t + n)) n t x h).trans ((plan_le (((best_fair hY hV n x₀).add hP).mul ct) n t x h).trans ?_)
    rw [sum_range_succ', Nat.zero_mul, add_zero, add_mul, add_comm]
    refine add_le_add (le_of_eq (congrArg (· * _) (Finset.sum_congr rfl fun i _ => by congr 1; ring))) (mul_le_mul_right (hB n x h) _)

lemma look_up (d) : ∀ t x h, look B M d t x h ≤ look B M (d + 1) t x h := by
  induction d with
  | zero => exact fun _ _ _ => zero_le
  | succ d ih => exact fun t x h => iInf_mono fun u => add_le_add le_rfl (mul_le_mul_right (step_mono (ih _) x h u) _)

lemma look_mono (t : ℕ) : Monotone fun d => look B M d t := monotone_nat_of_le_succ fun d x h => look_up d t x h

/-- The critic, against plans of any length `n`. -/
lemma look_any [Nonempty U] (hY : 0 < Y) (hV : ∀ n x, Measurable (best B M n x)) (hP : Fair M P) (hB : Back B M x₀ P) {n : ℕ} (hn : 0 < n) (d t x h) :
    wgt t * look B M d t x h ≤ (∑ i ∈ range d, wgt (t + i * n)) * (best B M n x₀ h + P h) := by
  refine (mul_le_mul_right (look_mono t (Nat.le_mul_of_pos_right d hn) x h) _).trans ?_
  rw [look_plan]; exact plan_again hY hV hP hB n d t x h

/-- **The critic sees far enough**: after `t` acts it says no more than twice what the best plan for `t + 1` acts from the first place loses, and the price of a place. -/
theorem look_le [Nonempty U] (hY : 0 < Y) (hV : ∀ n x, Measurable (best B M n x)) (hP : Fair M P) (hB : Back B M x₀ P) (d t x h) :
    look B M d t x h ≤ 2 * (best B M (t + 1) x₀ h + P h) := by
  have h1 := look_any hY hV hP hB t.succ_pos d t x h
  simp only [Nat.succ_eq_add_one, wgt_mul, ← mul_sum] at h1
  rw [mul_assoc] at h1
  exact ((ENNReal.mul_le_mul_iff_right (wgt0 t) (wgtt t)).1 h1).trans (mul_le_mul_left (wgt_sum d) _)

lemma look_meas [Countable U] (d) : ∀ t x, Measurable (look B M d t x) := by
  induction d with
  | zero => exact fun _ _ => measurable_const
  | succ d ih => exact fun t x => Measurable.iInf fun u => (miss_meas x u).add ((step_meas (ih _) x u).const_mul _)

/-- The critic: the equation used on and on. -/
noncomputable def own (B : Land k X U O) (M : Mind k H Y) (t : ℕ) (x : X) (h : H) : ℝ≥0∞ := ⨆ d, look B M d t x h

/-- **It solves the equation**, with finitely many acts, any places. -/
theorem own_is [Finite U] [Nonempty U] : Own B M (own B M) ∧ ∀ t x, Measurable (own B M t x) := by
  refine ⟨fun t x h => ?_, fun t x => Measurable.iSup fun d => look_meas d t x⟩
  have e1 : own B M t x h = ⨆ d, look B M (d + 1) t x h := le_antisymm (iSup_mono fun d => look_up d t x h) (iSup_le fun d => le_iSup (fun d => look B M d t x h) (d + 1))
  have e2 : ∀ u, now B M (own B M) t x h u = ⨆ d, now B M (look B M d) t x h u := fun u => by
    have e3 : step B M (own B M (t + 1)) x h u = ⨆ d, step B M (look B M d (t + 1)) x h u := step_sup (fun d x => look_meas d (t + 1) x) (look_mono (t + 1)) x h u
    simp only [now]
    rw [e3, ENNReal.mul_iSup, ENNReal.add_iSup]
  simp only [e1, e2]
  exact (iSup_iInf_of_monotone (f := fun u d => now B M (look B M d) t x h u) fun u d d' hd => add_le_add le_rfl (mul_le_mul_right (step_mono (fun x h => look_mono (t + 1) hd x h) x h u) _)).symm ▸ rfl

/-- **There is an agent that goes by it**, or by any critic, with finitely many acts: the first least one. -/
theorem goes_by [Finite U] [Nonempty U] [MeasurableSpace U] (hW : ∀ t x, Measurable (W t x)) :
    ∃ act : ℕ → X → H → U, (∀ t x, Measurable (act t x)) ∧ ∀ t x h, now B M W t x h (act t x h) = ⨅ u, now B M W t x h u := by
  classical
  obtain ⟨a, sa⟩ := exists_surjective_nat U
  have ml : ∀ t x u, Measurable fun h => now B M W t x h u := fun t x u => (miss_meas x u).add ((step_meas (hW _) x u).const_mul _)
  have ex : ∀ t x h, ∃ i, now B M W t x h (a i) ≤ ⨅ u, now B M W t x h u := fun t x h => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => now B M W t x h u)
    obtain ⟨i, rfl⟩ := sa u
    exact ⟨i, hu.le⟩
  exact ⟨fun t x h => a (Nat.find (ex t x h)), fun t x => measurable_from_nat.comp (measurable_find (ex t x) fun i => measurableSet_le (ml t x _) (Measurable.iInf (ml t x))),
    fun t x h => le_antisymm (Nat.find_spec (ex t x h)) (iInf_le _ _)⟩

/-- **There is one such critic** among those that grow no faster than the acts done, by a price that doesn't grow in the mean. -/
theorem own_one [Countable U] [Nonempty U] (hO : Own B M W) {C : H → ℝ≥0∞} (hC : Fair M C) (fin : ∀ h, C h ≠ ⊤) (hW : ∀ t x h, W t x h ≤ (t + 1 : ℕ) * C h) : W = own B M := by
  have lo : ∀ d t x h, look B M d t x h ≤ W t x h := fun d => by
    induction d with
    | zero => exact fun _ _ _ => zero_le
    | succ d ih => exact fun t x h => by rw [hO t x h]; exact iInf_mono fun u => add_le_add le_rfl (mul_le_mul_right (step_mono (ih _) x h u) _)
  have hi : ∀ d t x h, wgt t * W t x h ≤ wgt t * look B M d t x h + ((t + d + 1 : ℕ) : ℝ≥0∞)⁻¹ * C h := fun d => by
    induction d with
    | zero =>
      intro t x h
      rw [look, mul_zero, zero_add, add_zero]
      calc _ ≤ wgt t * ((t + 1 : ℕ) * C h) := mul_le_mul_right (hW t x h) _
        _ = _ := by rw [wgt, sq, ← mul_assoc, mul_assoc _ _ ((t + 1 : ℕ) : ℝ≥0∞), ENNReal.inv_mul_cancel (num0 t) (ENNReal.natCast_ne_top _), mul_one]
    | succ d ih =>
      intro t x h
      have ct : ((t + (d + 1) + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := ENNReal.inv_ne_top.2 (num0 _)
      rw [hO t x h, look, ENNReal.mul_iInf_of_ne (wgt0 t) (wgtt t), ENNReal.mul_iInf_of_ne (wgt0 t) (wgtt t), ENNReal.iInf_add]
      refine iInf_mono fun u => ?_
      rw [now, mul_add, mul_add, ← mul_assoc, ← mul_assoc, wgt_fade, ← step_mul (wgtt _), ← step_mul (wgtt _), add_assoc]
      refine add_le_add le_rfl ((step_mono (fun x h => (ih (t + 1) x h).trans (add_comm _ _).le) x h u).trans ?_)
      rw [step_add (f := fun _ h => _ * C h) fun _ => hC.meas.const_mul _, add_comm]
      refine add_le_add le_rfl ?_
      rw [show t + 1 + d + 1 = t + (d + 1) + 1 by omega]
      exact step_fair (hC.mul ct) x h u
  funext t x h
  refine le_antisymm ?_ (iSup_le fun d => lo d t x h)
  rw [← ENNReal.mul_le_mul_iff_right (wgt0 t) (wgtt t)]
  have lim : Filter.Tendsto (fun d : ℕ => wgt t * own B M t x h + ((t + d + 1 : ℕ) : ℝ≥0∞)⁻¹ * C h) Filter.atTop (nhds (wgt t * own B M t x h + 0 * C h)) := by
    refine tendsto_const_nhds.add (ENNReal.Tendsto.mul_const ?_ (Or.inr (fin h)))
    have := ENNReal.tendsto_inv_nat_nhds_zero.comp (Filter.tendsto_add_atTop_nat (t + 1))
    refine this.congr fun d => ?_
    simp only [Function.comp]; congr 2; omega
  rw [zero_mul, add_zero] at lim
  exact ge_of_tendsto' lim fun d => (hi d t x h).trans (add_le_add (mul_le_mul_right (le_iSup (fun d => look B M d t x h) d) _) le_rfl)

/-! ### What the agent loses -/

/-- **Along the agent's own life the critic telescopes**: what is lost, by the weight of any later act, is at most the critic at the start and the shortfalls on the agent's own acts. -/
lemma falls (hs : s ≠ ⊤) (hW : ∀ t x, Measurable (W t x)) (hg : Goes B M W s r act) {S : ℕ} (n) : ∀ t x h, t + n ≤ S + 1 → wgt S * (s * lost B M act n t x h) ≤ wgt t * (W t x h + tally B M act r n t x h) := by
  induction n with
  | zero => exact fun t x h _ => by rw [lost, tally, mul_zero, mul_zero]; exact zero_le
  | succ n ih =>
    intro t x h hS
    set u := act t x h with hu
    have m1 : ∀ x, Measurable fun h => wgt (t + 1) * W (t + 1) x h := fun x => (hW _ x).const_mul _
    calc _ = wgt S * (s * miss B M x h u) + step B M (fun x h => wgt S * (s * lost B M act n (t + 1) x h)) x h u := by rw [step_mul (wgtt S), step_mul hs, ← mul_add, ← mul_add]; rfl
      _ ≤ wgt t * (s * miss B M x h u) + step B M (fun x h => wgt (t + 1) * W (t + 1) x h + wgt (t + 1) * tally B M act r n (t + 1) x h) x h u :=
        add_le_add (mul_le_mul_left (wgt_down (by omega)) _) (step_mono (fun x h => (ih (t + 1) x h (by omega)).trans (mul_add _ _ _).le) x h u)
      _ = wgt t * (s * miss B M x h u + fade t * step B M (W (t + 1)) x h u) + wgt (t + 1) * step B M (tally B M act r n (t + 1)) x h u := by
        rw [step_add m1, step_mul (wgtt _), step_mul (wgtt _), mul_add, ← mul_assoc (wgt t) (fade t), wgt_fade, add_assoc]
      _ ≤ wgt t * (W t x h + r t x h) + wgt t * step B M (tally B M act r n (t + 1)) x h u := add_le_add (mul_le_mul_right (hg t x h) _) (mul_le_mul_left (wgt_down t.le_succ) _)
      _ = _ := by rw [tally, ← mul_add, add_assoc]

/-- **Up to twice its age** the agent loses four times what the critic says, and the shortfalls on its own way. -/
theorem falls_age (hs : s ≠ ⊤) (hW : ∀ t x, Measurable (W t x)) (hg : Goes B M W s r act) (t x h) : s * lost B M act (t + 1) t x h ≤ 4 * (W t x h + tally B M act r (t + 1) t x h) := by
  have h1 := falls (S := t + t) hs hW hg (t + 1) t x h (by omega)
  have h2 := h1.trans (mul_le_mul_left (wgt_far t) _)
  rw [mul_comm 4, mul_assoc] at h2
  exact (ENNReal.mul_le_mul_iff_right (wgt0 _) (wgtt _)).1 h2

end Critic
end OwnUnbroken
end Bamdp
