import BamdpReplanApprox

/-!
# Paying for changes in a potential of the memory, and what planning only a few steps ahead costs

Pay the agent `r + γ Φ(n-1, z') - Φ(n, z)`, with `Φ 0 = 0`. Over a whole life this changes nothing (`shapedRet_life`).
Over a block it is reward plus the leaf value `Φ` at the block's end (`shapedRet_eq`). An agent that maximises block by block
loses only through errors of the leaves, counted once per block (`leaf_loss_le`), and is never worse than a policy whose value
`Φ` is. But that floor can be all it gets: in `Clues` single blocks of evidence look useless, and nearly everything is lost.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {X A O P : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O] [MeasurableSpace P]

/-- The first `k` steps of a longer history. -/
def upto {N k : ℕ} (hk : k ≤ N) (τ : Hist A O N) : Hist A O k := fun i => τ (Fin.castLE hk i)

namespace Env

variable (E : Env X A O) (r : O → ℝ) (γ : ℝ≥0) (Φ : ℕ → X → ℝ) (x0 : X)

/-! ### Shaping -/

/-- Discounted sum of shaped rewards over `k` steps that end with `m` steps left. The state is computed from the history. -/
noncomputable def shaped (m k : ℕ) (τ : Hist A O k) : ℝ :=
  ∑ i : Fin k, (γ : ℝ) ^ (i : ℕ) * (r (τ i).2 + γ * Φ (m + k - (i + 1)) (E.state x0 (i + 1) (upto i.2 τ))
    - Φ (m + k - i) (E.state x0 i (upto i.2.le τ)))

/-- Expected shaped return over `k` steps that end with `m` steps left. -/
noncomputable def shapedRet (π : Policy A O) (m k : ℕ) : ℝ := ∫ τ, E.shaped r γ Φ x0 m k τ ∂(E.law x0 π k)

/-- On every single history the potential telescopes. -/
theorem shaped_eq : ∀ m k (τ : Hist A O k), E.shaped r γ Φ x0 m k τ
    = ∑ i : Fin k, (γ : ℝ) ^ (i : ℕ) * r (τ i).2 + γ ^ k * Φ m (E.state x0 k τ) - Φ (m + k) x0
  | m, 0, τ => by simp [shaped, state]
  | m, k + 1, τ => by
    have IH := shaped_eq (m + 1) k (Fin.init τ)
    have e : E.shaped r γ Φ x0 m (k + 1) τ = E.shaped r γ Φ x0 (m + 1) k (Fin.init τ)
        + (γ : ℝ) ^ k * (r (τ (Fin.last k)).2 + γ * Φ m (E.state x0 (k + 1) τ) - Φ (m + 1) (E.state x0 k (Fin.init τ))) := by
      rw [shaped, Fin.sum_univ_castSucc]
      congr 1
      · refine Finset.sum_congr rfl fun i _ => ?_
        rw [show m + (k + 1) = m + 1 + k by ring]
        rfl
      · simp only [Fin.val_last, show m + (k + 1) - (k + 1) = m by omega, show m + (k + 1) - k = m + 1 by omega]
        rfl
    rw [e, IH, Fin.sum_univ_castSucc, show m + (k + 1) = m + 1 + k by ring]
    simp only [Fin.val_castSucc, Fin.val_last, Fin.init]
    ring

variable {E r γ Φ x0} {W : ℕ → X → ℝ≥0∞}

/-- **Over a block, shaping is a leaf value.** For every history-dependent policy the shaped return of `k` steps is the plain
return plus `γ ^ k` times the expected potential of the state reached, minus a constant fixed before the block. -/
theorem shapedRet_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {m k : ℕ} (hfin : W (m + k) x0 ≠ ∞)
    (hΦ : Measurable (Φ m)) (hΦW : ∀ x, ‖Φ m x‖ₑ ≤ W m x) (π : Policy A O) :
    E.shapedRet r γ Φ x0 π m k = E.ret x0 π r γ k + γ ^ k * ∫ h, Φ m (E.state x0 k h) ∂(E.law x0 π k) - Φ (m + k) x0 := by
  have i1 := hW.integrable_sum (π := π) hγ hr k m hfin
  have i2 := (hW.integrable_state (π := π) hγ hfin hΦ hΦW).const_mul ((γ : ℝ) ^ k)
  have e1 := integral_sub (i1.add i2) (integrable_const (Φ (m + k) x0))
  have e2 := integral_add i1 i2
  simp only [Pi.add_apply] at e1 e2
  rw [shapedRet, funext (E.shaped_eq r γ Φ x0 m k), e1, e2, integral_const_mul]
  simp [ret]

/-- **Over the whole life, shaping only subtracts a constant**, for every history-dependent policy. `Φ` need not be bounded or even
measurable: only `Φ 0 = 0` is used. -/
theorem shapedRet_life (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {N : ℕ} (hfin : W N x0 ≠ ∞)
    (h0 : ∀ x, Φ 0 x = 0) (π : Policy A O) : E.shapedRet r γ Φ x0 π 0 N = E.ret x0 π r γ N - Φ N x0 := by
  have i1 := hW.integrable_sum (π := π) hγ hr N 0 (by rwa [zero_add])
  rw [shapedRet, funext (E.shaped_eq r γ Φ x0 0 N)]
  simp only [h0, mul_zero, add_zero, zero_add]
  rw [integral_sub i1 (integrable_const _)]
  simp [ret]

/-- The same policies are optimal with and without shaping. -/
theorem shaped_optimal_iff (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {N : ℕ} (hfin : W N x0 ≠ ∞)
    (h0 : ∀ x, Φ 0 x = 0) (π : Policy A O) :
    (∀ π', E.shapedRet r γ Φ x0 π' 0 N ≤ E.shapedRet r γ Φ x0 π 0 N) ↔ ∀ π', E.ret x0 π' r γ N ≤ E.ret x0 π r γ N := by
  simp only [shapedRet_life hW hγ hr hfin h0, sub_le_sub_iff_right]

/-! ### Planning to a leaf -/

variable (E r γ) in
/-- Best value of `d` more steps that end with `m` steps left and are then worth `f`. -/
noncomputable def ahead (f : X → ℝ) : ℕ → X → ℝ
  | 0 => f
  | d + 1 => fun x => ⨆ a, E.backup r γ (ahead f d) x a

variable (E r γ) in
/-- Value of `d` steps of `g`, ending with `m` steps left, and then `f`. With `r = 0` it is the discounted mean of `f` there. -/
noncomputable def run (g : ℕ → X → A) (m : ℕ) (f : X → ℝ) : ℕ → X → ℝ
  | 0 => f
  | d + 1 => fun x => E.backup r γ (run g m f d) x (g (m + d + 1) x)

variable (E r γ Φ) in
/-- What each action is worth to an agent that, with `n` steps left, plans down to `leaf n` steps left and trusts `Φ` there. -/
noncomputable def leafQ (leaf : ℕ → ℕ) : ℕ → X → A → ℝ
  | 0, _, _ => 0
  | n + 1, x, a => E.backup r γ (E.ahead r γ (Φ (leaf (n + 1))) (n - leaf (n + 1))) x a

/-- Leaves of an agent that plans block by block: inside a block the leaf stays, and a new block starts where the last ended. -/
structure Blocks (leaf : ℕ → ℕ) : Prop where
  zero : leaf 0 = 0
  step : ∀ n, leaf (n + 1) = n ∨ leaf (n + 1) = leaf n

lemma Blocks.le {leaf : ℕ → ℕ} (h : Blocks leaf) : ∀ n, leaf n ≤ n
  | 0 => h.zero.le
  | n + 1 => by rcases h.step n with e | e <;> have := h.le n <;> omega

lemma Blocks.lt {leaf : ℕ → ℕ} (h : Blocks leaf) (n : ℕ) : leaf (n + 1) ≤ n := by
  rcases h.step n with e | e <;> have := h.le n <;> omega

lemma Blocks.mono {leaf : ℕ → ℕ} (h : Blocks leaf) (n : ℕ) : leaf n ≤ leaf (n + 1) := by
  rcases h.step n with e | e <;> have := h.le n <;> omega

/-- Episodes of `L` steps, aligned with the end of life. The first one is shorter if `L` does not divide the life. `L = 0` gives
one episode as long as life. -/
def episodes (L n : ℕ) : ℕ := L * ((n - 1) / L)

lemma blocks_episodes (L : ℕ) : Blocks (episodes L) where
  zero := by simp [episodes]
  step n := by
    cases n with
    | zero => simp [episodes]
    | succ n =>
      simp only [episodes, Nat.add_sub_cancel, Nat.succ_div]
      split_ifs with h
      · left
        have := Nat.div_mul_cancel h
        rw [Nat.succ_div_of_dvd h] at this
        rw [mul_comm]; exact this
      · right; rw [add_zero]

lemma Envelope.scale (hW : E.Envelope r γ W) {C : ℝ≥0∞} (hC : 1 ≤ C) (hC' : C ≠ ∞) : E.Envelope r γ fun n x => C * W n x where
  meas n := (hW.meas n).const_mul C
  step n x a := by
    refine le_trans ?_ (mul_le_mul_right (hW.step n x a) C)
    rw [← lintegral_const_mul' _ _ hC']
    refine lintegral_mono fun o => ?_
    rw [mul_add, mul_left_comm]
    exact add_le_add_left (le_mul_of_one_le_left' hC) _

lemma Envelope.noReward (hW : E.Envelope r γ W) : E.Envelope (fun _ => 0) γ W where
  meas := hW.meas
  step n x a := (lintegral_mono fun o => by simp).trans (hW.step n x a)

lemma measurable_backup_at (hr : Measurable r) {V : X → ℝ} (hV : Measurable V) {g : X → A} (hg : Measurable g) :
    Measurable fun x => E.backup r γ V x (g x) :=
  (measurable_backup (E := E) (γ := γ) hr hV).comp (f := fun x => (x, g x)) (measurable_id.prodMk hg)

section Finite

variable [Finite A] [Nonempty A]

lemma le_top_backup (f : X → ℝ) (x : X) (a : A) : E.backup r γ f x a ≤ ⨆ a, E.backup r γ f x a :=
  le_ciSup (f := fun a => E.backup r γ f x a) (Set.finite_range _).bddAbove a

lemma ahead_spec (hW : E.Envelope r γ W) (hr : Measurable r) {m : ℕ} {f : X → ℝ} (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) :
    ∀ d, Measurable (E.ahead r γ f d) ∧ ∀ x, ‖E.ahead r γ f d x‖ₑ ≤ W (m + d) x := by
  intro d
  induction d with
  | zero => simpa only [ahead, add_zero] using And.intro hf hfW
  | succ d ih =>
    obtain ⟨h1, h2⟩ := ih
    refine ⟨Measurable.iSup fun a => measurable_backup_at hr h1 (measurable_const (a := a)), fun x => ?_⟩
    rw [← add_assoc]
    obtain ⟨a, ha⟩ := exists_eq_ciSup_of_finite (f := fun a => E.backup r γ (E.ahead r γ f d) x a)
    change ‖⨆ a, E.backup r γ (E.ahead r γ f d) x a‖ₑ ≤ _
    rw [← ha]
    exact hW.backup_le h2 x a

lemma run_spec (hW : E.Envelope r γ W) (hr : Measurable r) {g : ℕ → X → A} (hg : ∀ n, Measurable (g n)) {m : ℕ} {f : X → ℝ}
    (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) :
    ∀ d, Measurable (E.run r γ g m f d) ∧ ∀ x, ‖E.run r γ g m f d x‖ₑ ≤ W (m + d) x := by
  intro d
  induction d with
  | zero => simpa only [run, add_zero] using And.intro hf hfW
  | succ d ih =>
    obtain ⟨h1, h2⟩ := ih
    rw [← add_assoc]
    exact ⟨measurable_backup_at hr h1 (hg _), fun x => hW.backup_le h2 x _⟩

lemma backup_mono (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) {n : ℕ} {f f' : X → ℝ}
    (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W n x) (hf' : Measurable f') (hfW' : ∀ x, ‖f' x‖ₑ ≤ W n x) (h : ∀ x, f x ≤ f' x)
    (x : X) (a : A) : E.backup r γ f x a ≤ E.backup r γ f' x a :=
  integral_mono (hW.integrable_backup hr hf hfW (hfin _ _) a) (hW.integrable_backup hr hf' hfW' (hfin _ _) a) fun _ =>
    add_le_add_right (mul_le_mul_of_nonneg_left (h _) γ.2) _

lemma backup_sub (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) {n : ℕ} {f f' : X → ℝ}
    (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W n x) (hf' : Measurable f') (hfW' : ∀ x, ‖f' x‖ₑ ≤ W n x) (x : X) (a : A) :
    E.backup r γ f x a - E.backup r γ f' x a = E.backup (fun _ => 0) γ (fun x => f x - f' x) x a := by
  rw [backup, backup, ← integral_sub (hW.integrable_backup hr hf hfW (hfin _ _) a) (hW.integrable_backup hr hf' hfW' (hfin _ _) a)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun o => ?_)
  dsimp only
  ring

lemma ahead_mono (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) {m : ℕ} {f f' : X → ℝ}
    (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) (hf' : Measurable f') (hfW' : ∀ x, ‖f' x‖ₑ ≤ W m x) (h : ∀ x, f x ≤ f' x) :
    ∀ d x, E.ahead r γ f d x ≤ E.ahead r γ f' d x
  | 0, x => h x
  | d + 1, x => ciSup_mono (Set.finite_range _).bddAbove fun a =>
      backup_mono hW hr hfin (ahead_spec hW hr hf hfW d).1 (ahead_spec hW hr hf hfW d).2 (ahead_spec hW hr hf' hfW' d).1
        (ahead_spec hW hr hf' hfW' d).2 (ahead_mono hW hr hfin hf hfW hf' hfW' h d) x a

lemma ahead_add (f : X → ℝ) (d : ℕ) : ∀ e, E.ahead r γ (E.ahead r γ f d) e = E.ahead r γ f (d + e)
  | 0 => rfl
  | e + 1 => by
    funext x
    change ⨆ a, E.backup r γ (E.ahead r γ (E.ahead r γ f d) e) x a = ⨆ a, E.backup r γ (E.ahead r γ f (d + e)) x a
    rw [ahead_add f d e]

lemma ahead_Vstar (m : ℕ) : ∀ d, E.ahead r γ (E.Vstar r γ m) d = E.Vstar r γ (m + d)
  | 0 => rfl
  | d + 1 => by
    funext x
    change ⨆ a, E.backup r γ (E.ahead r γ (E.Vstar r γ m) d) x a = ⨆ a, E.backup r γ (E.Vstar r γ (m + d)) x a
    rw [ahead_Vstar m d]

lemma Vstar_spec (hW : E.Envelope r γ W) (hr : Measurable r) (n : ℕ) :
    Measurable (E.Vstar r γ n) ∧ ∀ x, ‖E.Vstar r γ n x‖ₑ ≤ W n x := by
  have h := ahead_spec hW hr (m := 0) (f := E.Vstar r γ 0) measurable_const (by simp [Vstar]) n
  rwa [ahead_Vstar, zero_add] at h

/-- Any `d` steps of a fixed rule are worth at most the best `d` steps. -/
lemma run_le_ahead (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) {g : ℕ → X → A}
    (hg : ∀ n, Measurable (g n)) {m : ℕ} {f : X → ℝ} (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) :
    ∀ d x, E.run r γ g m f d x ≤ E.ahead r γ f d x
  | 0, _ => le_rfl
  | d + 1, x => (backup_mono hW hr hfin (run_spec hW hr hg hf hfW d).1 (run_spec hW hr hg hf hfW d).2 (ahead_spec hW hr hf hfW d).1
      (ahead_spec hW hr hf hfW d).2 (run_le_ahead hW hr hfin hg hf hfW d) x _).trans (le_top_backup _ x _)

/-- Changing the leaf value changes the value of `d` steps by the mean change at the leaf. -/
lemma run_sub (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) {g : ℕ → X → A}
    (hg : ∀ n, Measurable (g n)) {m : ℕ} {f f' : X → ℝ} (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) (hf' : Measurable f')
    (hfW' : ∀ x, ‖f' x‖ₑ ≤ W m x) : ∀ d x,
    E.run r γ g m f d x - E.run r γ g m f' d x = E.run (fun _ => 0) γ g m (fun x => f x - f' x) d x
  | 0, _ => rfl
  | d + 1, x => by
    simp only [run]
    rw [backup_sub hW hr hfin (run_spec hW hr hg hf hfW d).1 (run_spec hW hr hg hf hfW d).2 (run_spec hW hr hg hf' hfW' d).1
      (run_spec hW hr hg hf' hfW' d).2]
    simp only [run_sub hW hr hfin hg hf hfW hf' hfW' d]

lemma abs_backup_le (f : X → ℝ) {ε : ℝ} (h : ∀ x, |f x| ≤ ε) (x : X) (a : A) : |E.backup (fun _ => 0) γ f x a| ≤ γ * ε := by
  have := norm_integral_le_of_norm_le_const (μ := E.obs (x, a)) (f := fun o => (0 : ℝ) + γ * f (E.step x a o)) (C := γ * ε)
    (Filter.Eventually.of_forall fun o => by
      rw [zero_add, Real.norm_eq_abs, abs_mul, NNReal.abs_eq]
      exact mul_le_mul_of_nonneg_left (h _) γ.2)
  simpa [backup] using this

lemma abs_run_le {g : ℕ → X → A} {m : ℕ} {f : X → ℝ} {ε : ℝ} (h : ∀ x, |f x| ≤ ε) :
    ∀ d x, |E.run (fun _ => 0) γ g m f d x| ≤ γ ^ d * ε
  | 0, x => by simpa [run] using h x
  | d + 1, x => by
    rw [pow_succ', mul_assoc]
    exact abs_backup_le _ (abs_run_le h d) x _

/-- Lookahead shrinks leaf errors by the discount only. -/
lemma abs_ahead_sub_le (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) {m : ℕ} {f f' : X → ℝ}
    (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) (hf' : Measurable f') (hfW' : ∀ x, ‖f' x‖ₑ ≤ W m x) {ε : ℝ}
    (h : ∀ x, |f x - f' x| ≤ ε) : ∀ d x, |E.ahead r γ f d x - E.ahead r γ f' d x| ≤ γ ^ d * ε
  | 0, x => by simpa [ahead] using h x
  | d + 1, x => by
    have key : ∀ a, |E.backup r γ (E.ahead r γ f d) x a - E.backup r γ (E.ahead r γ f' d) x a| ≤ γ ^ (d + 1) * ε := fun a => by
      rw [backup_sub hW hr hfin (ahead_spec hW hr hf hfW d).1 (ahead_spec hW hr hf hfW d).2 (ahead_spec hW hr hf' hfW' d).1
        (ahead_spec hW hr hf' hfW' d).2, pow_succ', mul_assoc]
      exact abs_backup_le _ (abs_ahead_sub_le hW hr hfin hf hfW hf' hfW' h d) x a
    simp only [ahead]
    rw [abs_sub_le_iff, sub_le_iff_le_add, sub_le_iff_le_add]
    exact ⟨ciSup_le fun a => by linarith [(abs_le.1 (key a)).2, le_top_backup (E := E) (r := r) (γ := γ) (E.ahead r γ f' d) x a],
      ciSup_le fun a => by linarith [(abs_le.1 (key a)).1, le_top_backup (E := E) (r := r) (γ := γ) (E.ahead r γ f d) x a]⟩

/-! ### The agent -/

variable {leaf : ℕ → ℕ} {g gs : ℕ → X → A} {N : ℕ}

lemma claimed_leafQ (h0 : leaf 0 = 0) (hl : ∀ n, leaf (n + 1) ≤ n) (hΦ0 : ∀ x, Φ 0 x = 0) :
    ∀ n, claimed (E.leafQ r γ Φ leaf) n = E.ahead r γ (Φ (leaf n)) (n - leaf n)
  | 0 => by funext x; simp [claimed, h0, ahead, hΦ0]
  | n + 1 => by
    funext x
    rw [show n + 1 - leaf (n + 1) = n - leaf (n + 1) + 1 by have := hl n; omega]
    rfl

lemma leafQ_spec (hW : E.Envelope r γ W) (hr : Measurable r) (hl : ∀ n, leaf (n + 1) ≤ n) (hΦ : ∀ n, Measurable (Φ n))
    (hΦW : ∀ n x, ‖Φ n x‖ₑ ≤ W n x) (n : ℕ) : (Measurable fun q : X × A => E.leafQ r γ Φ leaf n q.1 q.2)
      ∧ ∀ x a, ‖E.leafQ r γ Φ leaf n x a‖ₑ ≤ W n x := by
  cases n with
  | zero => exact ⟨measurable_const, fun x a => by simp [leafQ]⟩
  | succ n =>
    obtain ⟨h1, h2⟩ := ahead_spec hW hr (hΦ (leaf (n + 1))) (hΦW _) (n - leaf (n + 1))
    rw [Nat.add_sub_cancel' (hl n)] at h2
    exact ⟨measurable_backup hr h1, hW.backup_le h2⟩

/-- **What the agent maximises is what it is paid.** From `m + d` steps left, `ahead (Φ m) d` is the most any history-dependent
policy gets from the next `d` rewards plus the leaf, and playing a maximiser of the plan attains it. -/
theorem ahead_isGreatest (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) {m d : ℕ} (hfin : W (m + d) x0 ≠ ∞)
    [MeasurableSingletonClass A] {f : X → ℝ} (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W m x) :
    IsGreatest (Set.range fun π : Policy A O => E.ret x0 π r γ d + γ ^ d * ∫ h, f (E.state x0 d h) ∂(E.law x0 π d))
      (E.ahead r γ f d x0) := by
  let V : ℕ → X → ℝ := fun n => if n < m then fun _ => 0 else E.ahead r γ f (n - m)
  have hV : ∀ n, Measurable (V n) ∧ ∀ x, ‖V n x‖ₑ ≤ W n x := by
    intro n
    by_cases h : n < m
    · simp [V, h, measurable_const]
    · simp only [V, h, ite_false]
      have := ahead_spec hW hr hf hfW (n - m)
      rwa [Nat.add_sub_cancel' (not_lt.1 h)] at this
  have hVm : ∀ i, V (m + i) = E.ahead r γ f i := fun i => by simp [V]
  have key := fun π : Policy A O => value_eq_ret_add (π := π) hW hγ hr (fun n => (hV n).1) (fun n => (hV n).2) d m hfin
  have hj : ∀ j ∈ Finset.range d, ∀ x, V (m + d - 1 - j + 1) x = ⨆ a, E.backup r γ (V (m + d - 1 - j)) x a := fun j hj x => by
    have := Finset.mem_range.1 hj
    rw [show m + d - 1 - j = m + (d - 1 - j) by omega, add_assoc, hVm, hVm]
    rfl
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun n x a => E.backup r γ (V (n - 1)) x a) fun n a =>
    measurable_backup_at hr (hV (n - 1)).1 measurable_const
  have hVs : V m = f := hVm 0
  constructor
  · refine ⟨E.play x0 (m + d) g hg.meas, ?_⟩
    have h := key (E.play x0 (m + d) g hg.meas)
    rw [hVm, Finset.sum_eq_zero, add_zero, hVs] at h
    · exact h.symm
    · intro j hj'
      have hm : Measurable fun q : X × A => V (m + d - 1 - j + 1) q.1 - E.backup r γ (V (m + d - 1 - j)) q.1 q.2 :=
        ((hV _).1.comp measurable_fst).sub (measurable_backup hr (hV _).1)
      rw [integral_visit_det (F := fun x a => V (m + d - 1 - j + 1) x - E.backup r γ (V (m + d - 1 - j)) x a)
        (hg.meas (m + d - j)) rfl hm]
      refine mul_eq_zero_of_right _ (integral_eq_zero_of_ae (Filter.Eventually.of_forall fun h => ?_))
      have e : m + d - j = m + d - 1 - j + 1 := by have := Finset.mem_range.1 hj'; omega
      have hle := fun a => hg.le (m + d - j) (E.state x0 j h) a
      rw [e] at hle ⊢
      simp only [Nat.add_sub_cancel] at hle
      refine sub_eq_zero.2 ?_
      rw [hj j hj']
      exact le_antisymm (ciSup_le hle) (le_top_backup _ _ _)
  · rintro _ ⟨π, rfl⟩
    have h := key π
    rw [hVm, hVs] at h
    dsimp only
    have : 0 ≤ ∑ j ∈ Finset.range d, (γ : ℝ) ^ j *
        ∫ q, (V (m + d - 1 - j + 1) q.1 - E.backup r γ (V (m + d - 1 - j)) q.1 q.2) ∂(E.visit x0 π j) := by
      refine Finset.sum_nonneg fun j hj' => mul_nonneg (by positivity) (integral_nonneg fun q => sub_nonneg.2 ?_)
      rw [hj j hj']
      exact le_top_backup _ _ _
    linarith

/-- **The floor.** If one step of lookahead never lowers `Φ` below itself, the agent earns at least `Φ`, whether it replans at every
step or in blocks. Every value of a policy is such a `Φ` (`policy_value_grows`), and so is the best value in a family of plans
(`best_plan_grows`). -/
theorem le_ret_leaf (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) (h0 : leaf 0 = 0)
    (hl : ∀ n, leaf (n + 1) ≤ n) (hm : ∀ n, leaf n ≤ leaf (n + 1)) (hΦ : ∀ n, Measurable (Φ n)) (hΦW : ∀ n x, ‖Φ n x‖ₑ ≤ W n x)
    (hΦ0 : ∀ x, Φ 0 x = 0) (hg : IsGreedy (E.leafQ r γ Φ leaf) g)
    (hgrow : ∀ n x, Φ (n + 1) x ≤ ⨆ a, E.backup r γ (Φ n) x a) :
    Φ N x0 ≤ E.ahead r γ (Φ (leaf N)) (N - leaf N) x0
      ∧ E.ahead r γ (Φ (leaf N)) (N - leaf N) x0 ≤ E.ret x0 (E.play x0 N g hg.meas) r γ N := by
  have up : ∀ m d x, Φ (m + d) x ≤ E.ahead r γ (Φ m) d x := by
    intro m d
    induction d with
    | zero => exact fun _ => le_rfl
    | succ d ih =>
      intro x
      refine (hgrow (m + d) x).trans (ciSup_mono (Set.finite_range _).bddAbove fun a => ?_)
      have h := ahead_spec hW hr (hΦ m) (hΦW m) d
      exact backup_mono hW hr hfin (hΦ _) (hΦW _) h.1 h.2 ih x a
  have hle : ∀ n, leaf n ≤ n := fun n => by cases n with
    | zero => exact h0.le
    | succ n => have := hl n; omega
  have hc := claimed_leafQ (E := E) (r := r) (γ := γ) h0 hl hΦ0
  refine ⟨by have := up (leaf N) (N - leaf N) x0; rwa [Nat.add_sub_cancel' (hle N)] at this, ?_⟩
  rw [ret_greedy_eq hW hγ hr (hfin _ _) (fun n => (leafQ_spec hW hr hl hΦ hΦW n).1) (fun n => (leafQ_spec hW hr hl hΦ hΦW n).2) hg, hc]
  refine le_sub_self_iff _ |>.2 (Finset.sum_nonpos fun j _ => mul_nonpos_of_nonneg_of_nonpos (by positivity)
    (integral_nonpos fun q => ?_))
  generalize N - 1 - j = n
  have h1 := ahead_spec hW hr (hΦ (leaf (n + 1))) (hΦW _) (n - leaf (n + 1))
  have h2 := ahead_spec hW hr (hΦ (leaf n)) (hΦW _) (n - leaf n)
  rw [Nat.add_sub_cancel' (hl n)] at h1
  rw [Nat.add_sub_cancel' (hle n)] at h2
  simp only [bellmanErr, leafQ, hc]
  refine sub_nonpos.2 (backup_mono hW hr hfin h1.1 h1.2 h2.1 h2.2 (fun x => ?_) _ _)
  have e : leaf n + (leaf (n + 1) - leaf n) = leaf (n + 1) := Nat.add_sub_cancel' (hm n)
  have h3 := ahead_spec hW hr (hΦ (leaf n)) (hΦW _) (leaf (n + 1) - leaf n)
  rw [e] at h3
  have h4 := ahead_mono hW hr hfin (hΦ (leaf (n + 1))) (hΦW _) h3.1 h3.2 (fun x => by
    have := up (leaf n) (leaf (n + 1) - leaf n) x; rwa [e] at this) (n - leaf (n + 1)) x
  rwa [ahead_add, show leaf (n + 1) - leaf n + (n - leaf (n + 1)) = n - leaf n by have := hl n; have := hm n; omega] at h4

/-- The exact value of a policy that reads state and steps left never falls below itself after one step of lookahead. -/
lemma policy_value_grows {p : ℕ → X → A} (hp : ∀ n x, Φ (n + 1) x = E.backup r γ (Φ n) x (p (n + 1) x)) (n : ℕ) (x : X) :
    Φ (n + 1) x ≤ ⨆ a, E.backup r γ (Φ n) x a := by
  rw [hp]; exact le_top_backup _ _ _

/-- The same for the best value in a family of plans, for instance settling on the best single behaviour. -/
lemma best_plan_grows [Countable P] [MeasurableSingletonClass P] {F : Plans P X A} {b : ℕ → X → P} (hW : E.Envelope r γ W)
    (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) (hb : IsGreedy (E.planV r γ F) b) (n : ℕ) (x : X) :
    claimed (E.planV r γ F) (n + 1) x ≤ ⨆ a, E.backup r γ (claimed (E.planV r γ F) n) x a := by
  rw [hb.claimed_eq]
  exact (sub_nonneg.1 (switchGain_nonneg hW hr hfin hb n x (b (n + 1) x))).trans (le_top_backup _ _ _)

/-- **Replanning with any leaves.** With leaf errors at most `ε m`, the loss is at most twice the discounted leaf errors, one for
every step at which the agent plans. -/
theorem Vstar_sub_ret_le_any [MeasurableSingletonClass A] (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r)
    (hfin : ∀ n x, W n x ≠ ∞) (hl : ∀ n, leaf (n + 1) ≤ n) (hΦ : ∀ n, Measurable (Φ n)) (hΦW : ∀ n x, ‖Φ n x‖ₑ ≤ W n x)
    (hg : IsGreedy (E.leafQ r γ Φ leaf) g) {ε : ℕ → ℝ} (hε : ∀ m x, |Φ m x - E.Vstar r γ m x| ≤ ε m) :
    E.Vstar r γ N x0 - E.ret x0 (E.play x0 N g hg.meas) r γ N
      ≤ 2 * ∑ j ∈ Finset.range N, (γ : ℝ) ^ (N - leaf (N - j)) * ε (leaf (N - j)) := by
  obtain ⟨gs, hgs⟩ := exists_greedy (Q := E.Qstar r γ) fun n a => by
    cases n with
    | zero => exact measurable_const
    | succ n => exact measurable_backup_at hr (Vstar_spec hW hr n).1 measurable_const
  rw [regret_eq hW hγ hr (hfin _ _) hgs, Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => ?_
  have hj' := Finset.mem_range.1 hj
  obtain ⟨n, hn⟩ : ∃ n, N - j = n + 1 := ⟨N - 1 - j, by omega⟩
  have hln := hl n
  have e1 : N - leaf (N - j) = j + (n + 1 - leaf (n + 1)) := by rw [hn]; omega
  have m : Measurable fun q : X × A => E.Vstar r γ (n + 1) q.1 - E.Qstar r γ (n + 1) q.1 q.2 :=
    ((Vstar_spec hW hr _).1.comp measurable_fst).sub (measurable_Qstar hr hgs _)
  rw [show N - 1 - j + 1 = n + 1 by omega, e1, hn, pow_add]
  rw [show 2 * ((γ : ℝ) ^ j * γ ^ (n + 1 - leaf (n + 1)) * ε (leaf (n + 1)))
    = γ ^ j * (2 * (γ ^ (n + 1 - leaf (n + 1)) * ε (leaf (n + 1)))) by ring]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [integral_visit_det (F := fun x a => E.Vstar r γ (n + 1) x - E.Qstar r γ (n + 1) x a) (hg.meas (N - j)) rfl m]
  have key : ∀ x a, |E.leafQ r γ Φ leaf (n + 1) x a - E.Qstar r γ (n + 1) x a| ≤ γ ^ (n + 1 - leaf (n + 1)) * ε (leaf (n + 1)) := by
    intro x a
    have h1 := ahead_spec hW hr (hΦ (leaf (n + 1))) (hΦW _) (n - leaf (n + 1))
    have h2 := Vstar_spec hW hr n
    rw [Nat.add_sub_cancel' hln] at h1
    have hV := Vstar_spec hW hr (leaf (n + 1))
    have h3 := abs_ahead_sub_le hW hr hfin (hΦ (leaf (n + 1))) (hΦW _) hV.1 hV.2 (hε _) (n - leaf (n + 1))
    rw [ahead_Vstar, Nat.add_sub_cancel' hln] at h3
    simp only [leafQ, Qstar]
    rw [backup_sub hW hr hfin h1.1 h1.2 h2.1 h2.2, show n + 1 - leaf (n + 1) = n - leaf (n + 1) + 1 by omega, pow_succ', mul_assoc]
    exact abs_backup_le _ h3 x a
  have b : ∀ x, E.Vstar r γ (n + 1) x - E.Qstar r γ (n + 1) x (g (N - j) x)
      ≤ 2 * (γ ^ (n + 1 - leaf (n + 1)) * ε (leaf (n + 1))) := by
    intro x
    have h1 := hgs.claimed_eq n x
    rw [claimed_Qstar] at h1
    have h2 := (abs_le.1 (key x (gs (n + 1) x))).1
    have h3 := (abs_le.1 (key x (g (n + 1) x))).2
    have h4 := hg.le (n + 1) x (gs (n + 1) x)
    rw [h1, hn]
    linarith
  have b0 : ∀ x, 0 ≤ E.Vstar r γ (n + 1) x - E.Qstar r γ (n + 1) x (g (N - j) x) := fun x =>
    sub_nonneg.2 ((hgs.le _ _ _).trans_eq (by rw [← hgs.claimed_eq n x, claimed_Qstar]))
  refine (integral_mono_of_nonneg (Filter.Eventually.of_forall fun h => b0 _) (integrable_const _)
    (Filter.Eventually.of_forall fun h => b _)).trans_eq ?_
  simp

/-! ### Blocks: each leaf counts once -/

lemma Blocks.const {leaf : ℕ → ℕ} (h : Blocks leaf) {m : ℕ} : ∀ d, leaf (m + d) = m → ∀ i ≤ d, 0 < i → leaf (m + i) = m
  | 0, _, i, hi, h0 => by omega
  | d + 1, e, i, hi, h0 => by
    rcases Nat.lt_or_ge d i with hi' | hi'
    · rwa [show i = d + 1 by omega]
    · refine h.const d ?_ i hi' h0
      rcases h.step (m + d) with e' | e'
      · rw [← add_assoc] at e; omega
      · rw [← e', add_assoc]; exact e

/-- Inside a block the agent carries out the plan it started with, so the block is worth what was planned. -/
lemma run_leaf (hB : Blocks leaf) (hg : IsGreedy (E.leafQ r γ Φ leaf) g) {m : ℕ} :
    ∀ d, (0 < d → leaf (m + d) = m) → E.run r γ g m (Φ m) d = E.ahead r γ (Φ m) d
  | 0, _ => rfl
  | d + 1, h => by
    have e := h (Nat.succ_pos d)
    have IH := run_leaf hB hg d fun hd => hB.const (d + 1) e d (Nat.le_succ d) hd
    funext x
    have hle := hg.le (m + d + 1) x
    simp only [leafQ, show leaf (m + d + 1) = m from e, Nat.add_sub_cancel_left] at hle
    simp only [run, IH]
    exact le_antisymm (le_top_backup _ _ _) (ciSup_le hle)

lemma run_best (hgs : IsGreedy (E.Qstar r γ) gs) (m : ℕ) : ∀ d, E.run r γ gs m (E.Vstar r γ m) d = E.Vstar r γ (m + d)
  | 0 => rfl
  | d + 1 => by
    funext x
    simp only [run, run_best hgs m d]
    exact (hgs.claimed_eq (m + d) x).symm

/-- A block starts with `n` steps left: at birth, or where the plan before it ended. -/
def Starts (leaf : ℕ → ℕ) (N n : ℕ) : Prop := n = N ∨ leaf (n + 1) = n

instance (leaf : ℕ → ℕ) (N n : ℕ) : Decidable (Starts leaf N n) := inferInstanceAs (Decidable (_ ∨ _))

/-- **Exact loss of planning in blocks.** At each block start the agent meets, what is lost is what one block of its own play,
followed by the optimum, falls short of the optimum. Nothing is lost between block starts. -/
theorem Vstar_sub_ret_eq_blocks (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞)
    (hB : Blocks leaf) (hg : ∀ n, Measurable (g n)) :
    E.Vstar r γ N x0 - E.ret x0 (E.play x0 N g hg) r γ N = ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ h, (if Starts leaf N (N - j) then E.Vstar r γ (N - j) (E.state x0 j h)
        - E.run r γ g (leaf (N - j)) (E.Vstar r γ (leaf (N - j))) (N - j - leaf (N - j)) (E.state x0 j h) else 0)
        ∂(E.law x0 (E.play x0 N g hg) j) := by
  let D : ℕ → X → ℝ := fun n => E.run r γ g (leaf n) (E.Vstar r γ (leaf n)) (n - leaf n)
  let V : ℕ → X → ℝ := fun n => if Starts leaf N n then E.Vstar r γ n else D n
  have hD : ∀ n, Measurable (D n) ∧ ∀ x, ‖D n x‖ₑ ≤ W n x := fun n => by
    have hV := Vstar_spec hW hr (leaf n)
    have h := run_spec hW hr hg hV.1 hV.2 (n - leaf n)
    rwa [Nat.add_sub_cancel' (hB.le n)] at h
  have hV : ∀ n, Measurable (V n) ∧ ∀ x, ‖V n x‖ₑ ≤ W n x := fun n => by
    by_cases h : Starts leaf N n
    · simpa only [V, h, ite_true] using Vstar_spec hW hr n
    · simpa only [V, h, ite_false] using hD n
  have hstep : ∀ n < N, ∀ x, D (n + 1) x = E.backup r γ (V n) x (g (n + 1) x) := by
    intro n hn x
    have hl := hB.lt n
    have e : n + 1 - leaf (n + 1) = n - leaf (n + 1) + 1 := by omega
    have e' : leaf (n + 1) + (n - leaf (n + 1)) + 1 = n + 1 := by omega
    simp only [D, e, run, e']
    congr 1
    by_cases h : leaf (n + 1) = n
    · simp only [V, Starts, h, or_true, ite_true, Nat.sub_self]; rfl
    · have h' := (hB.step n).resolve_left h
      have h2 : leaf n ≠ n := h' ▸ h
      simp only [V, Starts, hn.ne, or_false, ite_false, D, h', h2]
  have h00 : ∀ x, V 0 x = 0 := fun x => by
    by_cases h : Starts leaf N 0
    · simp only [V, h, ite_true]; rfl
    · simp only [V, h, ite_false, D, hB.zero, Nat.sub_self]; rfl
  have key := value_sub_ret (x0 := x0) (N := N) hW hγ hr (hfin _ _) (fun n => (hV n).1) (fun n => (hV n).2) h00 (E.play x0 N g hg)
  have hVN : V N x0 = E.Vstar r γ N x0 := by simp [V, Starts]
  rw [← hVN, key, add_sub_cancel_left]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hj' := Finset.mem_range.1 hj
  obtain ⟨n, hn⟩ : ∃ n, N - j = n + 1 := ⟨N - 1 - j, by omega⟩
  have e : N - 1 - j = n := by omega
  rw [e, integral_visit_det (F := fun x a => V (n + 1) x - E.backup r γ (V n) x a) (hg (N - j)) rfl
    (((hV _).1.comp measurable_fst).sub (measurable_backup hr (hV _).1)), hn]
  congr 2 with h
  rw [← hstep n (by omega)]
  by_cases hs : Starts leaf N (n + 1)
  · simp only [V, hs, ite_true, D]
  · simp only [V, hs, ite_false, sub_self]

/-- **The price of truncation, on the paths that matter.** The agent plans in blocks and trusts `Φ` at their ends. It loses, once per
block, at most this: from the block start it really reaches, the mean leaf error `V* - Φ` where the optimum `gs` would end the
block, less the mean leaf error where the agent itself ends it. (`run (fun _ => 0)` is the discounted mean at the leaf.) A leaf
that is wrong by a constant costs nothing; under-rated leaves matter where the optimum goes, over-rated ones where the agent goes. -/
theorem leaf_loss_le (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞) (hB : Blocks leaf)
    (hΦ : ∀ n, Measurable (Φ n)) (hΦW : ∀ n x, ‖Φ n x‖ₑ ≤ W n x) (hg : IsGreedy (E.leafQ r γ Φ leaf) g)
    (hgs : IsGreedy (E.Qstar r γ) gs) :
    E.Vstar r γ N x0 - E.ret x0 (E.play x0 N g hg.meas) r γ N ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ h, (if Starts leaf N (N - j) then
        E.run (fun _ => 0) γ gs (leaf (N - j)) (fun x => E.Vstar r γ (leaf (N - j)) x - Φ (leaf (N - j)) x)
            (N - j - leaf (N - j)) (E.state x0 j h)
          - E.run (fun _ => 0) γ g (leaf (N - j)) (fun x => E.Vstar r γ (leaf (N - j)) x - Φ (leaf (N - j)) x)
            (N - j - leaf (N - j)) (E.state x0 j h) else 0)
        ∂(E.law x0 (E.play x0 N g hg.meas) j) := by
  rw [Vstar_sub_ret_eq_blocks hW hγ hr hfin hB hg.meas]
  refine Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left ?_ (by positivity)
  have hj' := Finset.mem_range.1 hj
  by_cases hs : Starts leaf N (N - j)
  swap
  · simp [hs]
  simp only [hs, ite_true]
  generalize hn : N - j = n
  have hln := Nat.add_sub_cancel' (hB.le n)
  have hf : W (n + j) x0 ≠ ∞ := hfin _ _
  have hV := Vstar_spec hW hr (leaf n)
  have hVn := Vstar_spec hW hr n
  have rs := fun {g' : ℕ → X → A} (hg' : ∀ n, Measurable (g' n)) {f : X → ℝ} (hf : Measurable f) (hfW : ∀ x, ‖f x‖ₑ ≤ W (leaf n) x) => by
    have h := run_spec hW hr hg' hf hfW (n - leaf n)
    rw [hln] at h
    exact h
  have int := fun {f : X → ℝ} (h : Measurable f ∧ ∀ x, ‖f x‖ₑ ≤ W n x) =>
    hW.integrable_state (π := E.play x0 N g hg.meas) hγ hf h.1 h.2
  simp only [← run_sub hW hr hfin hgs.meas hV.1 hV.2 (hΦ _) (hΦW _), ← run_sub hW hr hfin hg.meas hV.1 hV.2 (hΦ _) (hΦW _)]
  refine integral_mono ((int hVn).sub (int (rs hg.meas hV.1 hV.2)))
    (((int (rs hgs.meas hV.1 hV.2)).sub (int (rs hgs.meas (hΦ _) (hΦW _)))).sub
      ((int (rs hg.meas hV.1 hV.2)).sub (int (rs hg.meas (hΦ _) (hΦW _))))) fun h => ?_
  have h1 := congrFun (run_best hgs (leaf n) (n - leaf n)) (E.state x0 j h)
  rw [hln] at h1
  have h2 := congrFun (run_leaf (m := leaf n) hB hg (n - leaf n) fun _ => by rw [hln]) (E.state x0 j h)
  have h3 := run_le_ahead hW hr hfin hgs.meas (hΦ (leaf n)) (hΦW _) (n - leaf n) (E.state x0 j h)
  linarith

/-- Summing over block starts is summing over leaves. -/
lemma sum_starts (hB : Blocks leaf) (u : ℕ → ℝ) (N : ℕ) :
    ∑ j ∈ Finset.range N, (if Starts leaf N (N - j) then u (leaf (N - j)) else 0)
      = ∑ m ∈ Finset.range N, if leaf (m + 1) = m then u m else 0 := by
  have h1 : ∀ N, ∑ j ∈ Finset.range N, (if Starts leaf N (N - j) then u (leaf (N - j)) else 0)
      = ∑ i ∈ Finset.range N, if Starts leaf N (i + 1) then u (leaf (i + 1)) else 0 := fun N => by
    rw [← Finset.sum_range_reflect]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [show N - (N - 1 - j) = j + 1 by have := Finset.mem_range.1 hj; omega]
  rw [h1]
  induction N with
  | zero => simp
  | succ N ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ← ih]
    have hN : Starts leaf (N + 1) (N + 1) := Or.inl rfl
    simp only [hN, ite_true]
    cases N with
    | zero => simp [Nat.le_zero.1 (hB.lt 0)]
    | succ k =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      have e : ∀ n i, i < n → ∀ M, (∀ j ≤ n, j ≠ M) →
          (if Starts leaf M (i + 1) then u (leaf (i + 1)) else 0) = if leaf (i + 2) = i + 1 then u (leaf (i + 1)) else 0 := by
        intro n i hi M hM
        simp only [Starts, hM (i + 1) hi, false_or]
      have e1 := Finset.sum_congr rfl fun i hi => e k i (Finset.mem_range.1 hi) (k + 1 + 1) fun j hj => by omega
      have e2 := Finset.sum_congr rfl fun i hi => e k i (Finset.mem_range.1 hi) (k + 1) fun j hj => by omega
      have hk : Starts leaf (k + 1) (k + 1) := Or.inl rfl
      have hk' : Starts leaf (k + 1 + 1) (k + 1) ↔ leaf (k + 2) = k + 1 := by simp [Starts]
      rw [e1, e2]
      simp only [hk, hk', ite_true]
      rcases hB.step (k + 1) with h | h
      · simp only [show k + 1 + 1 = k + 2 from rfl] at h ⊢
        simp only [h, ite_true]
      · by_cases h' : leaf (k + 2) = k + 1
        · simp only [show k + 1 + 1 = k + 2 from rfl, h', ite_true]
        · simp only [show k + 1 + 1 = k + 2 from rfl] at h ⊢
          have h2 : leaf (k + 1) ≠ k + 1 := h ▸ h'
          simp only [h, h2, ite_false, add_zero]

/-- **The price of truncation by the size of leaf errors.** Each leaf counts once, twice its error, discounted from birth. The last
leaf, at death, is exact. The factor `2` is sharp: `two_leaf_errors_sharp`. -/
theorem Vstar_sub_ret_le_blocks [MeasurableSingletonClass A] (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r)
    (hfin : ∀ n x, W n x ≠ ∞) (hB : Blocks leaf) (hΦ : ∀ n, Measurable (Φ n)) (hΦW : ∀ n x, ‖Φ n x‖ₑ ≤ W n x)
    (hg : IsGreedy (E.leafQ r γ Φ leaf) g) {ε : ℕ → ℝ} (hε : ∀ m x, |Φ m x - E.Vstar r γ m x| ≤ ε m) :
    E.Vstar r γ N x0 - E.ret x0 (E.play x0 N g hg.meas) r γ N
      ≤ 2 * ∑ m ∈ Finset.range N, if leaf (m + 1) = m then (γ : ℝ) ^ (N - m) * ε m else 0 := by
  obtain ⟨gs, hgs⟩ := exists_greedy (Q := E.Qstar r γ) fun n a => by
    cases n with
    | zero => exact measurable_const
    | succ n => exact measurable_backup_at hr (Vstar_spec hW hr n).1 measurable_const
  refine (leaf_loss_le hW hγ hr hfin hB hΦ hΦW hg hgs).trans ?_
  rw [← sum_starts hB (fun m => (γ : ℝ) ^ (N - m) * ε m) N, Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => ?_
  have hj' := Finset.mem_range.1 hj
  by_cases hs : Starts leaf N (N - j)
  swap
  · simp [hs]
  simp only [hs, ite_true]
  have hl := hB.le (N - j)
  have hε' : ∀ x, |E.Vstar r γ (leaf (N - j)) x - Φ (leaf (N - j)) x| ≤ ε (leaf (N - j)) := fun x => by
    rw [abs_sub_comm]; exact hε _ x
  have b := fun (g' : ℕ → X → A) x => abs_run_le (E := E) (γ := γ) (g := g') (m := leaf (N - j)) hε' (N - j - leaf (N - j)) x
  refine (mul_le_mul_of_nonneg_left ((Real.le_norm_self _).trans (norm_integral_le_of_norm_le_const
    (C := 2 * ((γ : ℝ) ^ (N - j - leaf (N - j)) * ε (leaf (N - j)))) (ae_of_all _ fun h => ?_))) (by positivity)).trans_eq ?_
  · rw [Real.norm_eq_abs]
    refine (abs_sub _ _).trans ?_
    linarith [b gs (E.state x0 j h), b g (E.state x0 j h)]
  · rw [show N - leaf (N - j) = j + (N - j - leaf (N - j)) by omega, pow_add]
    simp only [probReal_univ, mul_one]
    ring

lemma episodes_dvd (L m : ℕ) : episodes L (m + 1) = m ↔ L ∣ m := by
  rw [episodes, Nat.add_sub_cancel]
  exact ⟨fun h => ⟨_, h.symm⟩, Nat.mul_div_cancel'⟩

/-- The same for episodes of `L` steps: only the leaf errors at multiples of `L` count. -/
theorem Vstar_sub_ret_le_episodes [MeasurableSingletonClass A] (L : ℕ) (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r)
    (hfin : ∀ n x, W n x ≠ ∞) (hΦ : ∀ n, Measurable (Φ n)) (hΦW : ∀ n x, ‖Φ n x‖ₑ ≤ W n x)
    (hg : IsGreedy (E.leafQ r γ Φ (episodes L)) g) {ε : ℕ → ℝ} (hε : ∀ m x, |Φ m x - E.Vstar r γ m x| ≤ ε m) :
    E.Vstar r γ N x0 - E.ret x0 (E.play x0 N g hg.meas) r γ N
      ≤ 2 * ∑ m ∈ (Finset.range N).filter (L ∣ ·), (γ : ℝ) ^ (N - m) * ε m := by
  rw [Finset.sum_filter]
  simpa only [episodes_dvd] using Vstar_sub_ret_le_blocks hW hγ hr hfin (blocks_episodes L) hΦ hΦW hg hε

/-- The return of a rule is its value by backward recursion. -/
theorem ret_play_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞)
    (hg : ∀ n, Measurable (g n)) : E.ret x0 (E.play x0 N g hg) r γ N = E.run r γ g 0 (fun _ => 0) N x0 := by
  let V : ℕ → X → ℝ := E.run r γ g 0 fun _ => 0
  have hV : ∀ n, Measurable (V n) ∧ ∀ x, ‖V n x‖ₑ ≤ W n x := fun n => by
    simpa only [zero_add] using run_spec hW hr hg (m := 0) (f := fun _ => 0) measurable_const (by simp) n
  have key := value_sub_ret (x0 := x0) (N := N) hW hγ hr (hfin _ _) (fun n => (hV n).1) (fun n => (hV n).2) (fun _ => rfl)
    (E.play x0 N g hg)
  refine (add_eq_left.2 (Finset.sum_eq_zero fun j hj => ?_)).symm.trans key.symm
  have hj' := Finset.mem_range.1 hj
  obtain ⟨n, hn⟩ : ∃ n, N - j = n + 1 := ⟨N - 1 - j, by omega⟩
  rw [show N - 1 - j = n by omega, integral_visit_det (F := fun x a => V (n + 1) x - E.backup r γ (V n) x a) (hg (N - j)) rfl
    (((hV (n + 1)).1.comp measurable_fst).sub (measurable_backup hr (hV n).1)), hn]
  have e : ∀ x, V (n + 1) x - E.backup r γ (V n) x (g (n + 1) x) = 0 := fun x => by
    simp only [V, run, zero_add, sub_self]
  simp only [e, integral_zero, mul_zero]

end Finite

/-- **The factor two is sharp**, for every life length and discount. One bright and one dark state, both known; the action picks
the next state. Leaves that are `ε` too low on the bright one and `ε` too high on the dark one leave the agent indifferent, so it
may sit in the dark for life, and loses exactly the bound of `Vstar_sub_ret_le_blocks`. -/
theorem two_leaf_errors_sharp (hγ : 0 < γ) (ε : ℝ) (hε : 0 ≤ ε) (N : ℕ) :
    ∃ (E : Env Bool Bool Bool) (r : Bool → ℝ) (Φ : ℕ → Bool → ℝ) (g : ℕ → Bool → Bool)
      (hg : IsGreedy (E.leafQ r γ Φ (episodes 1)) g), (∀ x, Φ 0 x = 0) ∧
      (∀ m x, |Φ m x - E.Vstar r γ m x| ≤ if m = 0 then 0 else ε) ∧
      E.Vstar r γ N false - E.ret false (E.play false N g hg.meas) r γ N
        = 2 * ∑ m ∈ (Finset.range N).filter (1 ∣ ·), (γ : ℝ) ^ (N - m) * if m = 0 then 0 else ε := by
  let r : Bool → ℝ := fun o => if o then 2 * ε else 0
  let E := small fun x _ => x
  have hr : Measurable r := measurable_of_countable _
  have hW : E.Envelope r γ _ := envelope_of_bounded (C := ‖2 * ε‖ₑ) fun o => by cases o <;> simp [r]
  have hfin := bounded_ne_top (γ := γ) (2 * ε)
  have hsup : ∀ (V : Bool → ℝ) x, V false ≤ V true → ⨆ a, E.backup r γ V x a = r x + γ * V true := fun V x h => by
    simp only [E, small_backup]
    refine le_antisymm (ciSup_le fun a => ?_) (le_ciSup (f := fun a => r x + γ * V a) (Set.finite_range _).bddAbove true)
    cases a
    · exact add_le_add_right (mul_le_mul_of_nonneg_left h γ.2) _
    · exact le_rfl
  have hV : ∀ n, E.Vstar r γ n false ≤ E.Vstar r γ n true ∧ ∀ x, E.Vstar r γ (n + 1) x = r x + γ * E.Vstar r γ n true := by
    intro n
    induction n with
    | zero => exact ⟨le_rfl, fun x => hsup _ x le_rfl⟩
    | succ n ih =>
      have h : E.Vstar r γ (n + 1) false ≤ E.Vstar r γ (n + 1) true := by
        rw [ih.2, ih.2]; simp only [r, ite_true, Bool.false_eq_true, ite_false]; linarith
      exact ⟨h, fun x => hsup _ x h⟩
  let Φ : ℕ → Bool → ℝ := fun n _ => if n = 0 then 0 else E.Vstar r γ n false + ε
  have hQ : ∀ n x a, E.leafQ r γ Φ (episodes 1) (n + 1) x a = r x + γ * Φ n false := fun n x a => by
    have e : episodes 1 (n + 1) = n := (episodes_dvd 1 n).2 (one_dvd _)
    rw [leafQ, e, Nat.sub_self, ahead]
    exact small_backup _ _ _ _ _
  have hg : IsGreedy (E.leafQ r γ Φ (episodes 1)) fun _ _ => false := ⟨fun _ => measurable_const, fun n x a => by
    cases n with
    | zero => exact le_rfl
    | succ n => rw [hQ, hQ]⟩
  refine ⟨E, r, Φ, _, hg, fun x => rfl, fun m x => ?_, ?_⟩
  · cases m with
    | zero => simp [Φ, Vstar]
    | succ m =>
      simp only [Φ, Nat.succ_ne_zero, ite_false, (hV m).2]
      cases x <;> simp only [r, ite_true, Bool.false_eq_true, ite_false] <;> rw [abs_le] <;> constructor <;> linarith
  · have hrun : ∀ n, E.run r γ (fun _ _ => false) 0 (fun _ => 0) n false = 0 := fun n => by
      induction n with
      | zero => rfl
      | succ n ih => rw [run]; refine (small_backup _ _ _ _ _).trans ?_; rw [ih]; simp [r]
    rw [ret_play_eq hW hγ hr (fun n _ => hfin n), hrun, sub_zero, Finset.sum_filter]
    simp only [one_dvd, ite_true]
    have ht : ∀ n, E.Vstar r γ n true = 2 * ∑ m ∈ Finset.range n, (γ : ℝ) ^ (n - (m + 1)) * ε := fun n => by
      induction n with
      | zero => simp [Vstar]
      | succ n ih =>
        rw [(hV n).2, ih, Finset.sum_range_succ, show n + 1 - (n + 1) = 0 by omega]
        have : ∑ m ∈ Finset.range n, (γ : ℝ) ^ (n + 1 - (m + 1)) * ε = γ * ∑ m ∈ Finset.range n, (γ : ℝ) ^ (n - (m + 1)) * ε := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun m hm => ?_
          rw [show n + 1 - (m + 1) = n - (m + 1) + 1 by have := Finset.mem_range.1 hm; omega, pow_succ]; ring
        rw [this]
        simp only [r, ite_true]; ring
    cases N with
    | zero => simp [Vstar]
    | succ n =>
      rw [(hV n).2, ht, Finset.sum_range_succ']
      simp only [r, Bool.false_eq_true, ite_false, zero_add, Nat.succ_ne_zero, ite_true, mul_zero, add_zero]
      rw [mul_left_comm, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun m hm => ?_
      rw [show n + 1 - (m + 1) = n - (m + 1) + 1 by have := Finset.mem_range.1 hm; omega, pow_succ]; ring

end Env

/-! ### The same for an agent in an unknown world -/

namespace DensityModel

open Env

variable {Θ S Z : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] {ν : Measure Θ} {μ : Measure O}
  [SigmaFinite ν] [SigmaFinite μ] {D : DensityModel ν μ S Z A} {r : O → ℝ} {γ : ℝ≥0} {w : ℕ → Z → ℝ} {z0 : Z} {N : ℕ}
  {Φ : ℕ → Z → ℝ}

variable (D r γ z0 N Φ) in
/-- Bayes expected shaped return: the agent lives in a true world drawn from the prior, and is paid reward plus the change in the
potential `Φ` of its memory. -/
noncomputable def bayesShaped (π : Policy A O) : ℝ :=
  ∫ θ, D.belief z0 θ * ∫ τ, D.memory.shaped r γ Φ z0 0 N τ ∂((D.world θ).law (D.phys z0) π N) ∂ν

/-- **Paying for changes in a potential of the memory changes no policy's return by more than one common constant.** -/
theorem bayesShaped_eq (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (h0 : ∀ z, Φ 0 z = 0) (π : Policy A O) :
    D.bayesShaped r γ z0 N Φ π = D.bayesReturn r γ z0 N π - Φ N z0 := by
  obtain ⟨h1, h2⟩ := bayesReturn_integrable hγ hr hw z0 N π
  have hp : ν.withDensity (fun θ => ENNReal.ofReal (D.belief z0 θ)) = D.toModel.post z0 := (densKer_apply D.belief_meas z0).symm
  rw [hp] at h1 h2
  rw [bayesShaped, bayesReturn, ← integral_belief, ← integral_belief]
  have e : ∀ᵐ θ ∂(D.toModel.post z0), ∫ τ, D.memory.shaped r γ Φ z0 0 N τ ∂((D.world θ).law (D.phys z0) π N)
      = (D.world θ).ret (D.phys z0) π r γ N - Φ N z0 := by
    filter_upwards [h1] with θ hθ
    rw [funext (D.memory.shaped_eq r γ Φ z0 0 N)]
    simp only [h0, mul_zero, add_zero, zero_add]
    rw [integral_sub hθ (integrable_const _)]
    simp [ret]
  rw [integral_congr_ae e, integral_sub h2 (integrable_const _)]
  simp

/-- The Bayes-optimal policies are the same with and without shaping. -/
theorem bayesShaped_optimal_iff (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (h0 : ∀ z, Φ 0 z = 0) (π : Policy A O) :
    (∀ π', D.bayesShaped r γ z0 N Φ π' ≤ D.bayesShaped r γ z0 N Φ π)
      ↔ ∀ π', D.bayesReturn r γ z0 N π' ≤ D.bayesReturn r γ z0 N π := by
  simp only [bayesShaped_eq hγ hr hw h0, sub_le_sub_iff_right]

variable [Finite A] [Nonempty A] {g gs : ℕ → Z → A} {leaf : ℕ → ℕ}

/-- `leaf_loss_le` for the agent in an unknown world. The means run over the memories it really reaches. -/
theorem bayes_leaf_loss_le (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (hB : Blocks leaf) (hΦ : ∀ n, Measurable (Φ n))
    (hΦw : ∀ n z, |Φ n z| ≤ w n z) (hg : IsGreedy (D.memory.leafQ r γ Φ leaf) g) (hgs : IsGreedy (D.Qopt r γ) gs) :
    D.V r γ N z0 - D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) ≤ ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
      ∫ h, (if Starts leaf N (N - j) then
        D.memory.run (fun _ => 0) γ gs (leaf (N - j)) (fun z => D.V r γ (leaf (N - j)) z - Φ (leaf (N - j)) z)
            (N - j - leaf (N - j)) (D.memAfter z0 j h)
          - D.memory.run (fun _ => 0) γ g (leaf (N - j)) (fun z => D.V r γ (leaf (N - j)) z - Φ (leaf (N - j)) z)
            (N - j - leaf (N - j)) (D.memAfter z0 j h) else 0) ∂(D.memory.law z0 (D.play z0 N g hg.meas) j) := by
  have h := leaf_loss_le (x0 := z0) (N := N) (hw.envelope hr) hγ hr (fun _ _ => ENNReal.ofReal_ne_top) hB hΦ
    (fun n z => by rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hΦw n z)) hg (by rwa [Qopt_eq])
  simp only [V_eq] at h
  rwa [bayesReturn_eq hγ hr hw]

/-- Its size: twice the leaf errors, once per episode of `L` steps. The leaf at death is exact when `Φ 0 = 0`. -/
theorem bayes_loss_le_episodes [MeasurableSingletonClass A] (L : ℕ) (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w)
    (hΦ : ∀ n, Measurable (Φ n)) (hΦw : ∀ n z, |Φ n z| ≤ w n z) (hg : IsGreedy (D.memory.leafQ r γ Φ (episodes L)) g)
    {ε : ℕ → ℝ} (hε : ∀ m z, |Φ m z - D.V r γ m z| ≤ ε m) :
    D.V r γ N z0 - D.bayesReturn r γ z0 N (D.play z0 N g hg.meas)
      ≤ 2 * ∑ m ∈ (Finset.range N).filter (L ∣ ·), (γ : ℝ) ^ (N - m) * ε m := by
  have h := Vstar_sub_ret_le_episodes (x0 := z0) (N := N) L (hw.envelope hr) hγ hr (fun _ _ => ENNReal.ofReal_ne_top) hΦ
    (fun n z => by rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hΦw n z)) hg (ε := ε) (by simpa only [V_eq])
  rw [V_eq] at h
  rwa [bayesReturn_eq hγ hr hw]

/-- **The floor.** If one more step can always keep what `Φ` promises, the agent earns at least `Φ` at birth. This covers `Φ` the
exact value of a rule `p` (`bayes_floor_policy`), and the best plan in a family (`best_plan_grows`). -/
theorem bayes_floor (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (hB : Blocks leaf) (hΦ : ∀ n, Measurable (Φ n))
    (hΦw : ∀ n z, |Φ n z| ≤ w n z) (hΦ0 : ∀ z, Φ 0 z = 0) (hg : IsGreedy (D.memory.leafQ r γ Φ leaf) g)
    (hgrow : ∀ n z, Φ (n + 1) z ≤ ⨆ a, D.look r γ (Φ n) z a) :
    Φ N z0 ≤ D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) := by
  have h := le_ret_leaf (x0 := z0) (N := N) (hw.envelope hr) hγ hr (fun _ _ => ENNReal.ofReal_ne_top) hB.zero hB.lt hB.mono hΦ
    (fun n z => by rw [Real.eNorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (hΦw n z)) hΦ0 hg (by simpa only [look_eq])
  rw [bayesReturn_eq hγ hr hw]
  exact h.1.trans h.2

/-- With `Φ` the exact value of any rule `p`, planning in blocks does at least as well as `p`. -/
theorem bayes_floor_policy (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (hB : Blocks leaf) {p : ℕ → Z → A}
    (hp : ∀ n, Measurable (p n)) (hg : IsGreedy (D.memory.leafQ r γ (D.memory.run r γ p 0 fun _ => 0) leaf) g) :
    D.bayesReturn r γ z0 N (D.play z0 N p hp) ≤ D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) := by
  have hE := hw.envelope hr
  have hfin : ∀ n z, ENNReal.ofReal (w n z) ≠ ∞ := fun _ _ => ENNReal.ofReal_ne_top
  have hV := fun n => run_spec hE hr hp (m := 0) (f := fun _ => 0) measurable_const (by simp) n
  simp only [zero_add] at hV
  have h := le_ret_leaf (x0 := z0) (N := N) hE hγ hr hfin hB.zero hB.lt hB.mono (fun n => (hV n).1) (fun n => (hV n).2)
    (fun _ => rfl) hg (policy_value_grows (p := p) fun n x => by simp only [run, zero_add])
  rw [bayesReturn_eq hγ hr hw, bayesReturn_eq hγ hr hw]
  exact (ret_play_eq hE hγ hr hfin hp).trans_le (h.1.trans h.2)

/-- The ordinary episodic learner has `Φ = 0`: it is greedy for each episode alone. When no reward is negative it earns at least the
best return of its first episode. -/
theorem bayes_floor_episodic (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (hB : Blocks leaf) (hr0 : ∀ o, 0 ≤ r o)
    (hg : IsGreedy (D.memory.leafQ r γ (fun _ _ => 0) leaf) g) :
    D.memory.ahead r γ (fun _ => 0) (N - leaf N) z0 ≤ D.bayesReturn r γ z0 N (D.play z0 N g hg.meas) := by
  have h := le_ret_leaf (x0 := z0) (N := N) (hw.envelope hr) hγ hr (fun _ _ => ENNReal.ofReal_ne_top) hB.zero hB.lt hB.mono
    (fun _ => measurable_const) (fun n z => by simp) (fun _ => rfl) hg fun n z =>
      (integral_nonneg fun o => by simpa using hr0 o).trans (le_top_backup _ z (Classical.arbitrary A))
  rw [bayesReturn_eq hγ hr hw]
  exact h.2

end DensityModel

/-! ### Evidence that only pays when several blocks of it are combined

The world is good or bad. `sure` pays `s`. `big` pays `G` in a good world and costs `c` in a bad one. `probe` pays nothing: a good
world stays quiet, and a bad one sounds the alarm sooner or later. After `k` quiet probes the odds of bad to good are `b k`. -/

namespace Clues

open Env DensityModel

inductive Act | sure | big | probe
  deriving DecidableEq, Fintype

inductive Obs | sure | win | loss | quiet | alarm
  deriving DecidableEq, Fintype

/-- What the agent knows: nothing final, that the world is good, or that it is bad. -/
inductive Know | unsure | good | bad
  deriving DecidableEq, Fintype

instance : MeasurableSpace Act := ⊤
instance : MeasurableSpace Obs := ⊤
instance : MeasurableSpace Know := ⊤
instance : MeasurableSingletonClass Act := ⟨fun _ => trivial⟩
instance : MeasurableSingletonClass Obs := ⟨fun _ => trivial⟩
instance : MeasurableSingletonClass Know := ⟨fun _ => trivial⟩
instance : Nonempty Act := ⟨.sure⟩

lemma sum_obs (f : Obs → ℝ) : ∑ o, f o = f .sure + f .win + f .loss + f .quiet + f .alarm := by
  rw [show (Finset.univ : Finset Obs) = {.sure, .win, .loss, .quiet, .alarm} by decide]
  simp [add_assoc]

/-- Chance that the world is bad. -/
noncomputable def bad (b : ℕ → ℝ) : ℕ × Know → ℝ
  | (k, .unsure) => b k / (1 + b k)
  | (_, .good) => 0
  | (_, .bad) => 1

/-- What a good (`true`) or bad (`false`) world shows, after `k` probes. -/
noncomputable def lik (b : ℕ → ℝ) (θ : Bool) (k : ℕ) : Act → Obs → ℝ
  | .sure, .sure => 1
  | .big, .win => if θ then 1 else 0
  | .big, .loss => if θ then 0 else 1
  | .probe, .quiet => if θ then 1 else b (k + 1) / b k
  | .probe, .alarm => if θ then 0 else 1 - b (k + 1) / b k
  | _, _ => 0

def upd (z : ℕ × Know) : Act → Obs → ℕ × Know
  | .big, .win => (z.1, .good)
  | .big, .loss => (z.1, .bad)
  | .probe, .alarm => (z.1 + 1, .bad)
  | .probe, _ => (z.1 + 1, z.2)
  | _, _ => z

def count : ℕ → Act → ℕ
  | k, .probe => k + 1
  | k, _ => k

noncomputable def pay (G c s : ℝ) : Obs → ℝ
  | .sure => s
  | .win => G
  | .loss => -c
  | _ => 0

section World

variable {b : ℕ → ℝ} (h0 : ∀ k, 0 ≤ b k) (hb : ∀ k, b (k + 1) ≤ b k)

include h0 in
lemma bad_mem (z : ℕ × Know) : 0 ≤ bad b z ∧ bad b z ≤ 1 := by
  obtain ⟨k, _ | _ | _⟩ := z
  · have := h0 k
    exact ⟨div_nonneg this (by linarith), (div_le_one (by linarith)).2 (by linarith)⟩
  · simp [bad]
  · simp [bad]

include h0 hb in
lemma ratio_mem (k : ℕ) : 0 ≤ b (k + 1) / b k ∧ b (k + 1) / b k ≤ 1 :=
  ⟨div_nonneg (h0 _) (h0 _), div_le_one_of_le₀ (hb k) (h0 k)⟩

include h0 hb in
lemma ratio_mul (k : ℕ) : b k * (b (k + 1) / b k) = b (k + 1) :=
  mul_div_cancel_of_imp' fun h => le_antisymm (h ▸ hb k) (h0 _)

include h0 hb in
lemma lik_nonneg (θ : Bool) (k : ℕ) (a : Act) (o : Obs) : 0 ≤ lik b θ k a o := by
  obtain ⟨h1, h2⟩ := ratio_mem h0 hb k
  cases a <;> cases o <;> cases θ <;> simp [lik, h1, h2]

lemma lik_sum (θ : Bool) (k : ℕ) (a : Act) : ∑ o, lik b θ k a o = 1 := by
  rw [sum_obs]; cases a <;> cases θ <;> simp [lik]

/-- The world as an instance of the general model. The memory holds the number of probes and what is known. -/
noncomputable def model : DensityModel (Measure.count : Measure Bool) (Measure.count : Measure Obs) ℕ (ℕ × Know) Act where
  lik θ k a o := lik b θ k a o
  lik_meas := measurable_of_countable _
  lik_nonneg := lik_nonneg h0 hb
  lik_one θ k a := by rw [integral_count, lik_sum]
  move k a _ := count k a
  move_meas := measurable_of_countable _
  belief z θ := if θ then 1 - bad b z else bad b z
  belief_meas := measurable_of_countable _
  belief_nonneg z θ := by have := bad_mem h0 z; cases θ <;> simp [this.1, this.2]
  belief_one z := by simp [integral_count]
  pred z a o := (1 - bad b z) * lik b true z.1 a o + bad b z * lik b false z.1 a o
  pred_meas := measurable_of_countable _
  pred_nonneg z a o := by
    have := bad_mem h0 z
    exact add_nonneg (mul_nonneg (by linarith) (lik_nonneg h0 hb _ _ _ _)) (mul_nonneg this.1 (lik_nonneg h0 hb _ _ _ _))
  pred_one z a := by
    rw [integral_count, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, lik_sum, lik_sum]; ring
  upd := upd
  upd_meas := measurable_of_countable _
  phys := Prod.fst
  phys_meas := measurable_fst
  phys_upd z a o := by cases a <;> cases o <;> rfl
  bayes z a θ o := by
    obtain ⟨k, κ⟩ := z
    have e := ratio_mul h0 hb k
    have p0 : (1 + b k) ≠ 0 := by have := h0 k; positivity
    have p1 : (1 + b (k + 1)) ≠ 0 := by have := h0 (k + 1); positivity
    have e' : b k / (1 + b k) * (b (k + 1) / b k) = b (k + 1) / (1 + b k) := by rw [div_mul_eq_mul_div, e]
    cases a <;> cases o <;> cases κ <;> cases θ <;> simp [lik, upd, bad, mul_sub, e'] <;> field_simp <;> ring

variable {G c s : ℝ} {V : ℕ × Know → ℝ} {k : ℕ}

local notation "M" => DensityModel.memory (model h0 hb)
local notation "R" => pay G c s

lemma backup_eq (z : ℕ × Know) (a : Act) : (M).backup R 1 V z a
    = ∑ o, (R o + V (upd z a o)) * ((1 - bad b z) * lik b true z.1 a o + bad b z * lik b false z.1 a o) := by
  rw [look_eq, look, integral_count]
  simp only [NNReal.coe_one, one_mul]
  rfl

lemma backup_sure (z : ℕ × Know) : (M).backup R 1 V z .sure = s + V z := by
  rw [backup_eq h0 hb, sum_obs]; simp [lik, pay, upd]

lemma backup_big (z : ℕ × Know) : (M).backup R 1 V z .big
    = (1 - bad b z) * (G + V (z.1, .good)) + bad b z * (-c + V (z.1, .bad)) := by
  rw [backup_eq h0 hb, sum_obs]; simp [lik, pay, upd]; ring

lemma backup_probe_good : (M).backup R 1 V (k, .good) .probe = V (k + 1, .good) := by
  rw [backup_eq h0 hb, sum_obs]; simp [lik, pay, upd, bad]

lemma backup_probe_bad : (M).backup R 1 V (k, .bad) .probe = V (k + 1, .bad) := by
  rw [backup_eq h0 hb, sum_obs]; simp [lik, pay, upd, bad]; ring

lemma backup_probe : (M).backup R 1 V (k, .unsure) .probe
    = ((1 + b (k + 1)) * V (k + 1, .unsure) + (b k - b (k + 1)) * V (k + 1, .bad)) / (1 + b k) := by
  have p0 : (1 + b k) ≠ 0 := by have := h0 k; positivity
  have e := ratio_mul h0 hb k
  rw [backup_eq h0 hb, sum_obs]
  simp only [lik, pay, upd, bad, mul_zero, add_zero, zero_add, ite_true, Bool.false_eq_true, ite_false, mul_one]
  rw [mul_sub, mul_one, div_mul_eq_mul_div, e]
  field_simp
  ring

/-- One behaviour for life. -/
def stay : Plans Act (ℕ × Know) Act where
  act _ p _ := p
  next _ p _ := p
  act_meas _ := measurable_fst
  next_meas _ _ := measurable_const

variable (G c s) in
/-- The value of settling: of the best single behaviour under the current belief. -/
noncomputable def settle : ℕ → ℕ × Know → ℝ := claimed ((M).planV R 1 stay)

lemma plan_sure : ∀ n z, (M).planV R 1 stay n z .sure = n * s
  | 0, _ => by simp [planV]
  | n + 1, z => by
    refine (backup_sure h0 hb z).trans ?_
    simp only [stay]; rw [← stay, plan_sure n z]; push_cast; ring

lemma plan_big : ∀ n z, (M).planV R 1 stay n z .big = n * ((1 - bad b z) * G - bad b z * c)
  | 0, _ => by simp [planV]
  | n + 1, z => by
    refine (backup_big h0 hb z).trans ?_
    simp only [stay]; rw [← stay, plan_big n, plan_big n]; simp only [bad]; push_cast; ring

lemma plan_probe : ∀ n z, (M).planV R 1 stay n z .probe = 0
  | 0, _ => by simp [planV]
  | n + 1, (k, κ) => by
    have h : (fun x' => (M).planV R 1 stay n x' (stay.next n .probe x')) = fun _ => 0 := funext fun x => plan_probe n x
    simp only [planV, h]
    cases κ
    · exact (backup_probe h0 hb).trans (by simp)
    · exact backup_probe_good h0 hb
    · exact backup_probe_bad h0 hb

lemma le_settle (n : ℕ) (z : ℕ × Know) (a : Act) : (M).planV R 1 stay n z a ≤ settle h0 hb G c s n z := by
  cases n with
  | zero => exact le_rfl
  | succ n => exact le_ciSup (Set.finite_range _).bddAbove a

lemma settle_le (n : ℕ) (z : ℕ × Know) {C : ℝ} (h1 : n * s ≤ C) (h2 : n * ((1 - bad b z) * G - bad b z * c) ≤ C) (h3 : 0 ≤ C) :
    settle h0 hb G c s n z ≤ C := by
  cases n with
  | zero => exact h3
  | succ n =>
    refine ciSup_le fun a => ?_
    cases a
    · exact (plan_sure h0 hb _ _).trans_le h1
    · exact (plan_big h0 hb _ _).trans_le h2
    · exact (plan_probe h0 hb _ _).trans_le h3

variable (G c s) in
lemma pay_growth : (model h0 hb).Growth R 1 fun n _ => (|s| + |G| + |c|) * ∑ i ∈ Finset.range n, ((1 : ℝ≥0) : ℝ) ^ i :=
  growth_of_bounded (C := |s| + |G| + |c|) (measurable_of_countable _) (fun o => by
    cases o <;> simp only [pay, abs_neg, abs_zero] <;> linarith [abs_nonneg s, abs_nonneg G, abs_nonneg c]) (by positivity)

section Truncated

variable {N L m : ℕ} (hs : 0 < s) (hsG : s < G) (hc : 0 ≤ c) (hbL : ∀ i j, i ≤ j → b j ≤ b i)
  (h1 : G - s ≤ b L * (c + s)) (h2 : ∀ k < L, N * (G - s) < b k * (c + s))

include hs in
/-- Planning never promises less than playing safe. -/
lemma sure_le_ahead : ∀ d z, ((m + d : ℕ) : ℝ) * s ≤ (M).ahead R 1 (settle h0 hb G c s m) d z
  | 0, z => (plan_sure h0 hb m z).symm.trans_le (le_settle h0 hb m z _)
  | d + 1, z => by
    refine le_trans ?_ (le_top_backup _ z .sure)
    rw [backup_sure]
    have := sure_le_ahead d z
    push_cast at this ⊢; linarith

include hs hsG hc in
lemma ahead_known : ∀ d k, (M).ahead R 1 (settle h0 hb G c s m) d (k, .good) ≤ ((m + d : ℕ) : ℝ) * G
    ∧ (M).ahead R 1 (settle h0 hb G c s m) d (k, .bad) ≤ ((m + d : ℕ) : ℝ) * s
  | 0, k => by
    have hm : (0 : ℝ) ≤ m := m.cast_nonneg
    constructor <;> refine settle_le h0 hb _ _ ?_ ?_ ?_ <;> simp only [bad, add_zero] <;> nlinarith [mul_nonneg hm hc]
  | d + 1, k => by
    have h := ahead_known d
    have hn : (0 : ℝ) ≤ ((m + d : ℕ) : ℝ) := Nat.cast_nonneg _
    have e : ((m + (d + 1) : ℕ) : ℝ) = ((m + d : ℕ) : ℝ) + 1 := by push_cast; ring
    rw [e]
    constructor <;> refine ciSup_le fun a => ?_ <;> cases a
    · rw [backup_sure]; linarith [(h k).1]
    · rw [backup_big]; simp only [bad]; linarith [(h k).1]
    · rw [backup_probe_good]; linarith [(h (k + 1)).1]
    · rw [backup_sure]; linarith [(h k).2]
    · rw [backup_big]; simp only [bad]; linarith [(h k).2]
    · rw [backup_probe_bad]; linarith [(h (k + 1)).2]

include hs hsG hc h2 in
/-- If playing safe looks best after one more quiet probe, then with this much evidence safe beats both other actions. -/
lemma safe_best {d k : ℕ} (hk : k < L) (hN : m + d + 1 ≤ N)
    (h : (M).ahead R 1 (settle h0 hb G c s m) d (k + 1, .unsure) ≤ ((m + d : ℕ) : ℝ) * s) :
    (M).backup R 1 ((M).ahead R 1 (settle h0 hb G c s m) d) (k, .unsure) .big < ((m + d : ℕ) + 1 : ℝ) * s ∧
    (M).backup R 1 ((M).ahead R 1 (settle h0 hb G c s m) d) (k, .unsure) .probe < ((m + d : ℕ) + 1 : ℝ) * s := by
  have hk' := ahead_known h0 hb hs hsG hc (m := m) d
  have b0 := h0 k
  have b1 := h0 (k + 1)
  have p0 : (0 : ℝ) < 1 + b k := by linarith
  set n : ℝ := ((m + d : ℕ) : ℝ)
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have hN' : n + 1 ≤ N := by simp only [n]; exact_mod_cast hN
  constructor
  · rw [backup_big]
    simp only [bad]
    rw [show 1 - b k / (1 + b k) = 1 / (1 + b k) by field_simp; ring, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div,
      div_lt_iff₀ p0]
    have t1 := mul_le_mul_of_nonneg_left (hk' k).2 b0
    have t2 := h2 k hk
    have t3 := mul_le_mul_of_nonneg_right hN' (sub_nonneg.2 hsG.le)
    nlinarith [(hk' k).1]
  · rw [backup_probe, div_lt_iff₀ p0]
    have t1 := mul_le_mul_of_nonneg_left h (by linarith : (0 : ℝ) ≤ 1 + b (k + 1))
    have t2 := mul_le_mul_of_nonneg_left (hk' (k + 1)).2 (sub_nonneg.2 (hb k))
    nlinarith

include hs hsG hc hbL h1 h2 in
/-- While the evidence that fits in the block is not enough, the plan is worth no more than playing safe. -/
lemma ahead_unsure : ∀ d k, k + d ≤ L → m + d ≤ N →
    (M).ahead R 1 (settle h0 hb G c s m) d (k, .unsure) ≤ ((m + d : ℕ) : ℝ) * s
  | 0, k, hk, _ => by
    have hm : (0 : ℝ) ≤ m := m.cast_nonneg
    have b0 := h0 k
    have p0 : (0 : ℝ) < 1 + b k := by linarith
    have hm' : (1 - b k / (1 + b k)) * G - b k / (1 + b k) * c ≤ s := by
      rw [show (1 - b k / (1 + b k)) * G - b k / (1 + b k) * c = (G - b k * c) / (1 + b k) by field_simp; ring, div_le_iff₀ p0]
      have := mul_le_mul_of_nonneg_right (hbL k L hk) (by linarith : 0 ≤ c + s)
      nlinarith
    exact settle_le h0 hb _ _ le_rfl (mul_le_mul_of_nonneg_left hm' hm) (by positivity)
  | d + 1, k, hk, hN => by
    have ih := fun k hk => ahead_unsure d k hk (by omega)
    have e : ((m + (d + 1) : ℕ) : ℝ) = ((m + d : ℕ) : ℝ) + 1 := by push_cast; ring
    have hb' := safe_best h0 hb hs hsG hc h2 (d := d) (k := k) (m := m) (by omega) (by omega) (ih (k + 1) (by omega))
    rw [e]
    refine ciSup_le fun a => ?_
    cases a
    · rw [backup_sure]; linarith [ih k (by omega)]
    · exact hb'.1.le
    · exact hb'.2.le

variable {leaf : ℕ → ℕ} {g : ℕ → ℕ × Know → Act}

include hs hsG hc hbL h1 h2 in
/-- **The agent plans at most `L` steps ahead and values the leaf by settling. It never probes: it earns `N s`, no more.** -/
theorem truncated_earns (hB : Blocks leaf) (hL : ∀ n, n - leaf n ≤ L)
    (hg : IsGreedy ((M).leafQ R 1 (settle h0 hb G c s) leaf) g) :
    (model h0 hb).bayesReturn R 1 (0, .unsure) N ((model h0 hb).play (0, .unsure) N g hg.meas) = N * s := by
  have hw := pay_growth h0 hb G c s
  have hr : Measurable (pay G c s) := measurable_of_countable _
  have hsafe : ∀ n < N, g (n + 1) (0, .unsure) = .sure := by
    intro n hn
    have hl := hB.lt n
    have hd := hL (n + 1)
    have h := hg.le (n + 1) (0, .unsure) .sure
    have hu := ahead_unsure h0 hb hs hsG hc hbL h1 h2 (m := leaf (n + 1)) (n - leaf (n + 1)) 1 (by omega) (by omega)
    have hb' := safe_best h0 hb hs hsG hc h2 (m := leaf (n + 1)) (d := n - leaf (n + 1)) (k := 0) (by omega) (by omega) hu
    have hlow := sure_le_ahead h0 hb hs (G := G) (c := c) (m := leaf (n + 1)) (n - leaf (n + 1)) (0, .unsure)
    simp only [leafQ, backup_sure] at h
    cases hga : g (n + 1) (0, .unsure) with
    | sure => rfl
    | big => rw [hga] at h; linarith [hb'.1]
    | probe => rw [hga] at h; linarith [hb'.2]
  have hrun : ∀ n ≤ N, (M).run R 1 g 0 (fun _ => 0) n (0, .unsure) = n * s := by
    intro n
    induction n with
    | zero => intro _; simp [run]
    | succ n ih =>
      intro hn
      simp only [run, zero_add]
      rw [hsafe n (by omega), backup_sure, ih (by omega)]; push_cast; ring
  rw [bayesReturn_eq one_pos hr hw]
  exact (ret_play_eq (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hg.meas).trans (hrun N le_rfl)

end Truncated

/-! What the optimum gets: probe `B` times, then bet unless the alarm went. -/

lemma V_step (n : ℕ) (z : ℕ × Know) (a : Act) :
    (M).backup R 1 ((model h0 hb).V R 1 n) z a ≤ (model h0 hb).V R 1 (n + 1) z := by
  rw [← V_eq, ← V_eq]; exact le_top_backup _ z a

lemma V_known : ∀ n k, n * G ≤ (model h0 hb).V R 1 n (k, .good) ∧ n * s ≤ (model h0 hb).V R 1 n (k, .bad)
  | 0, _ => by simp [V]
  | n + 1, k => by
    have h := V_known n k
    have e1 := V_step h0 hb (G := G) (c := c) (s := s) n (k, .good) .big
    have e2 := V_step h0 hb (G := G) (c := c) (s := s) n (k, .bad) .sure
    rw [backup_big] at e1
    rw [backup_sure] at e2
    simp only [bad] at e1
    push_cast
    constructor <;> linarith [h.1, h.2]

/-- `B` probes and then `n + 1` steps. -/
theorem V_ge : ∀ B k n : ℕ, (n + 1) * G + b (k + B) * (n * s - c) + s * ∑ i ∈ Finset.range B, (b (k + i) - b (k + i + 1)) * (n + B - i)
    ≤ (1 + b k) * (model h0 hb).V R 1 (n + 1 + B) (k, .unsure)
  | 0, k, n => by
    have p0 : (0 : ℝ) < 1 + b k := by linarith [h0 k]
    have h := V_known h0 hb (G := G) (c := c) (s := s) n k
    have e := V_step h0 hb (G := G) (c := c) (s := s) n (k, .unsure) .big
    rw [backup_big] at e
    simp only [bad] at e
    rw [show 1 - b k / (1 + b k) = 1 / (1 + b k) by field_simp; ring, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div,
      div_le_iff₀ p0] at e
    simp only [Finset.range_zero, Finset.sum_empty, mul_zero, add_zero]
    have := mul_le_mul_of_nonneg_left h.2 (h0 k)
    linarith [h.1]
  | B + 1, k, n => by
    have p0 : (0 : ℝ) < 1 + b k := by linarith [h0 k]
    have ih := V_ge B (k + 1) n
    have h := (V_known h0 hb (G := G) (c := c) (s := s) (n + 1 + B) (k + 1)).2
    have e := V_step h0 hb (G := G) (c := c) (s := s) (n + 1 + B) (k, .unsure) .probe
    rw [backup_probe, div_le_iff₀ p0] at e
    have t := mul_le_mul_of_nonneg_left h (sub_nonneg.2 (hb k))
    rw [Finset.sum_range_succ', show k + (B + 1) = k + 1 + B by ring]
    have e' : ∑ i ∈ Finset.range B, (b (k + (i + 1)) - b (k + (i + 1) + 1)) * ((n : ℝ) + (B + 1 : ℕ) - (i + 1 : ℕ))
        = ∑ i ∈ Finset.range B, (b (k + 1 + i) - b (k + 1 + i + 1)) * (n + B - i) := Finset.sum_congr rfl fun i _ => by
      rw [show k + (i + 1) = k + 1 + i by ring]; push_cast; ring
    rw [e', show n + 1 + (B + 1) = n + 1 + B + 1 by ring]
    push_cast at t ⊢
    simp only [add_zero, sub_zero]
    linarith

end World

/-- Odds that halve (plus one) with every quiet probe and vanish after `B` of them: each quiet probe is worth one bit. -/
def bits (B k : ℕ) : ℝ := 2 ^ (B - k) - 1

lemma bits_nonneg (B k : ℕ) : 0 ≤ bits B k := sub_nonneg.2 (one_le_pow₀ one_le_two)

lemma bits_anti (B : ℕ) {i j : ℕ} (h : i ≤ j) : bits B j ≤ bits B i :=
  sub_le_sub_right (pow_le_pow_right₀ one_le_two (by omega)) _

/-- **The loss as a function of the parameters.** The proof that the world is good takes `L + 1` probes of one bit each. An agent
that plans at most `L` steps ahead and values the leaf by settling earns `N s`; the optimum earns at least
`(N - L - 1) / 2^(L+1)`. So its loss grows in proportion to its life, and as `s → 0` it keeps nothing. -/
theorem settling_leaf_loses (L N : ℕ) (hN : L + 1 < N) {s : ℝ} (hs : 0 < s) (hs1 : s < 1) {leaf : ℕ → ℕ} (hB : Blocks leaf)
    (hL : ∀ n, n - leaf n ≤ L) {g : ℕ → ℕ × Know → Act}
    (hg : IsGreedy ((model (bits_nonneg (L + 1)) fun k => bits_anti _ k.le_succ).memory.leafQ (pay 1 N s) 1
      (settle (bits_nonneg (L + 1)) (fun k => bits_anti _ k.le_succ) 1 N s) leaf) g) :
    let D := model (bits_nonneg (L + 1)) fun k => bits_anti _ k.le_succ
    D.bayesReturn (pay 1 N s) 1 (0, .unsure) N (D.play (0, .unsure) N g hg.meas) = N * s ∧
      (N - (L + 1)) / 2 ^ (L + 1) ≤ D.V (pay 1 N s) 1 N (0, .unsure) := by
  intro D
  have hN0 : (0 : ℝ) ≤ N := N.cast_nonneg
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast (by omega : 1 ≤ N)
  constructor
  · refine truncated_earns _ _ hs hs1 hN0 (fun i j => bits_anti _) ?_ ?_ hB hL hg
    · simp only [bits, show L + 1 - L = 1 by omega, pow_one]; linarith
    · intro k hk
      have h4 : (2 : ℝ) ^ 2 ≤ 2 ^ (L + 1 - k) := pow_le_pow_right₀ one_le_two (by omega)
      have : (3 : ℝ) ≤ bits (L + 1) k := by simp only [bits]; linarith
      have := mul_le_mul_of_nonneg_right this (by linarith : (0 : ℝ) ≤ N + s)
      nlinarith
  · obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 + (L + 1) := ⟨N - (L + 1) - 1, by omega⟩
    have h := V_ge (bits_nonneg (L + 1)) (fun k => bits_anti _ k.le_succ) (G := 1) (c := (n + 1 + (L + 1) : ℕ)) (s := s) (L + 1) 0 n
    have hz : bits (L + 1) (0 + (L + 1)) = 0 := by simp [bits]
    have hp : 1 + bits (L + 1) 0 = 2 ^ (L + 1) := by simp [bits]
    have hsum : 0 ≤ ∑ i ∈ Finset.range (L + 1), (bits (L + 1) (0 + i) - bits (L + 1) (0 + i + 1)) * ((n : ℝ) + (L + 1 : ℕ) - i) :=
      Finset.sum_nonneg fun i hi => mul_nonneg (sub_nonneg.2 (bits_anti _ (Nat.le_succ _))) (by
        have : (i : ℝ) ≤ (L + 1 : ℕ) := by exact_mod_cast (Finset.mem_range.1 hi).le
        have : (0 : ℝ) ≤ n := n.cast_nonneg
        linarith)
    rw [hz, hp, zero_mul, add_zero, mul_one] at h
    rw [div_le_iff₀ (by positivity), mul_comm]
    refine le_trans ?_ h
    refine le_trans (le_of_eq ?_) (le_add_of_nonneg_right (mul_nonneg hs.le hsum))
    push_cast; ring

/-- **Nearly everything can be lost**, however long the block: for every block length `L` and every fraction `δ` there is a world
where the optimum is positive and the agent earns less than `δ` of it. -/
theorem settling_leaf_loses_all (L : ℕ) (hL : 0 < L) {δ : ℝ} (hδ : 0 < δ) :
    ∃ (N : ℕ) (r : Obs → ℝ) (D : DensityModel (Measure.count : Measure Bool) (Measure.count : Measure Obs) ℕ (ℕ × Know) Act)
      (g : ℕ → ℕ × Know → Act) (hg : IsGreedy (D.memory.leafQ r 1 (claimed (D.memory.planV r 1 stay)) (episodes L)) g),
      0 < D.V r 1 N (0, .unsure) ∧
      D.bayesReturn r 1 (0, .unsure) N (D.play (0, .unsure) N g hg.meas) ≤ δ * D.V r 1 N (0, .unsure) := by
  have hp : (0 : ℝ) < 2 ^ (L + 2) := by positivity
  obtain ⟨s, hs, hs'⟩ := exists_between (lt_min (div_pos hδ hp) one_pos)
  obtain ⟨hs1, hs2⟩ := lt_min_iff.1 hs'
  let D := model (bits_nonneg (L + 1)) fun k => bits_anti _ k.le_succ
  let N := 2 * (L + 1)
  obtain ⟨g, hg⟩ := exists_greedy
    (Q := D.memory.leafQ (pay 1 N s) 1 (claimed (D.memory.planV (pay 1 N s) 1 stay)) (episodes L)) fun _ _ => measurable_of_countable _
  have hlen : ∀ n, n - episodes L n ≤ L := fun n => by
    have := Nat.div_add_mod (n - 1) L
    have := Nat.mod_lt (n - 1) hL
    simp only [episodes]; omega
  have h := settling_leaf_loses L N (by omega) hs hs2 (blocks_episodes L) hlen hg
  have hV : ((L : ℝ) + 1) / 2 ^ (L + 1) ≤ D.V (pay 1 N s) 1 N (0, .unsure) := by
    refine le_trans (le_of_eq ?_) h.2
    simp only [N]; push_cast; ring
  refine ⟨N, _, D, g, hg, lt_of_lt_of_le (by positivity) hV, h.1.trans_le ?_⟩
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hV hδ.le)
  rw [lt_div_iff₀ hp] at hs1
  rw [mul_div_assoc', le_div_iff₀ (by positivity)]
  have hL' : (0 : ℝ) ≤ L + 1 := by positivity
  calc (N : ℝ) * s * 2 ^ (L + 1) = (L + 1) * (s * 2 ^ (L + 2)) := by simp only [N]; push_cast; ring
    _ ≤ (L + 1) * δ := mul_le_mul_of_nonneg_left hs1.le hL'
    _ = δ * (L + 1) := mul_comm _ _

/-- **The measured case** (`probes 10 2` in `leaf_exact.py`): prior odds 3 to 1 against, two probes of one bit, bet `+1` or `-3`,
safe pay `0.3`, ten steps, replanning at every step. The agent earns `3`, the optimum at least `3.95`: it keeps under `76%`. -/
theorem settling_leaf_measured {g : ℕ → ℕ × Know → Act}
    (hg : IsGreedy ((model (bits_nonneg 2) fun k => bits_anti _ k.le_succ).memory.leafQ (pay 1 3 0.3) 1
      (settle (bits_nonneg 2) (fun k => bits_anti _ k.le_succ) 1 3 0.3) (episodes 1)) g) :
    let D := model (bits_nonneg 2) fun k => bits_anti _ k.le_succ
    D.bayesReturn (pay 1 3 0.3) 1 (0, .unsure) 10 (D.play (0, .unsure) 10 g hg.meas) = 3 ∧
      3.95 ≤ D.V (pay 1 3 0.3) 1 10 (0, .unsure) := by
  intro D
  constructor
  · refine (truncated_earns (N := 10) (L := 1) _ _ (by norm_num) (by norm_num) (by norm_num) (fun i j => bits_anti _) ?_ ?_
      (blocks_episodes 1) ?_ hg).trans (by norm_num)
    · norm_num [bits]
    · intro k hk
      obtain rfl : k = 0 := by omega
      norm_num [bits]
    · intro n; simp only [episodes, Nat.div_one, one_mul]; omega
  · have h := V_ge (bits_nonneg 2) (fun k => bits_anti _ k.le_succ) (G := 1) (c := 3) (s := 0.3) 2 0 7
    norm_num [bits, Finset.sum_range_succ] at h ⊢
    linarith

end Clues
end Bamdp

#print axioms Bamdp.Env.shapedRet_life
#print axioms Bamdp.Env.shaped_optimal_iff
#print axioms Bamdp.Env.shapedRet_eq
#print axioms Bamdp.Env.ahead_isGreatest
#print axioms Bamdp.Env.Vstar_sub_ret_eq_blocks
#print axioms Bamdp.Env.leaf_loss_le
#print axioms Bamdp.Env.Vstar_sub_ret_le_blocks
#print axioms Bamdp.Env.Vstar_sub_ret_le_any
#print axioms Bamdp.Env.two_leaf_errors_sharp
#print axioms Bamdp.Env.le_ret_leaf
#print axioms Bamdp.DensityModel.bayesShaped_eq
#print axioms Bamdp.DensityModel.bayesShaped_optimal_iff
#print axioms Bamdp.DensityModel.bayes_leaf_loss_le
#print axioms Bamdp.DensityModel.bayes_loss_le_episodes
#print axioms Bamdp.DensityModel.bayes_floor
#print axioms Bamdp.DensityModel.bayes_floor_policy
#print axioms Bamdp.DensityModel.bayes_floor_episodic
#print axioms Bamdp.Clues.truncated_earns
#print axioms Bamdp.Clues.V_ge
#print axioms Bamdp.Clues.settling_leaf_loses
#print axioms Bamdp.Clues.settling_leaf_loses_all
#print axioms Bamdp.Clues.settling_leaf_measured
